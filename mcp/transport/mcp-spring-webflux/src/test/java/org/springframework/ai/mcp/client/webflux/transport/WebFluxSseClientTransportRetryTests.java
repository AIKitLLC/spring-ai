/*
 * Copyright and licensing information for this source code can be found in
 * the NOTICE and LICENSE files distributed with this project.
 */

package org.springframework.ai.mcp.client.webflux.transport;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;

import io.modelcontextprotocol.json.McpJsonDefaults;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.test.StepVerifier;

import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.ExchangeFunction;
import org.springframework.web.reactive.function.client.WebClient;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Unit tests verifying bounded exponential backoff reconnect handling for
 * {@link WebFluxSseClientTransport} (spring-projects/spring-ai#7669).
 */
@Timeout(15)
class WebFluxSseClientTransportRetryTests {

	@Test
	void ioErrorsStopAfterMaxRetryAttemptsWithBackoff() {
		AtomicInteger attempts = new AtomicInteger();
		List<Long> timestampsNanos = new CopyOnWriteArrayList<>();

		ExchangeFunction failingExchange = request -> {
			int n = attempts.incrementAndGet();
			timestampsNanos.add(System.nanoTime());
			if (n >= 20) {
				return Mono.error(new IllegalStateException("unbounded-loop-guard: hit " + n + " attempts"));
			}
			return Mono.error(new IOException("simulated disconnect"));
		};

		WebFluxSseClientTransport transport = WebFluxSseClientTransport
			.builder(WebClient.builder().baseUrl("http://127.0.0.1:8080").exchangeFunction(failingExchange))
			.build();

		StepVerifier.create(transport.eventStream())
			.expectErrorSatisfies(
					ex -> assertThat(ex).isInstanceOf(IOException.class).hasMessageContaining("simulated disconnect"))
			.verify(Duration.ofSeconds(12));

		// 1 initial attempt + default maxRetryAttempts (5) retries = 6 total attempts
		assertThat(attempts.get()).isEqualTo(6);
		long elapsedMs = Duration.ofNanos(timestampsNanos.get(timestampsNanos.size() - 1) - timestampsNanos.get(0))
			.toMillis();
		assertThat(elapsedMs).isGreaterThan(500L);
	}

	@Test
	void customBuilderRetryConfigIsHonored() {
		AtomicInteger attempts = new AtomicInteger();
		ExchangeFunction failingExchange = request -> {
			int n = attempts.incrementAndGet();
			if (n >= 20) {
				return Mono.error(new IllegalStateException("unbounded-loop-guard: hit " + n + " attempts"));
			}
			return Mono.error(new IOException("simulated disconnect"));
		};

		WebFluxSseClientTransport transport = WebFluxSseClientTransport
			.builder(WebClient.builder().baseUrl("http://127.0.0.1:8080").exchangeFunction(failingExchange))
			.maxRetryAttempts(2)
			.retryBackoff(Duration.ofMillis(20), Duration.ofMillis(80))
			.build();

		StepVerifier.create(transport.eventStream())
			.expectErrorSatisfies(
					ex -> assertThat(ex).isInstanceOf(IOException.class).hasMessageContaining("simulated disconnect"))
			.verify(Duration.ofSeconds(5));

		// 1 initial attempt + 2 retries = 3 total attempts
		assertThat(attempts.get()).isEqualTo(3);
	}

	@Test
	void fatalNonIoErrorIsNotRetried() {
		AtomicInteger attempts = new AtomicInteger();
		ExchangeFunction fatalExchange = request -> {
			attempts.incrementAndGet();
			return Mono.error(new IllegalStateException("fatal protocol error"));
		};

		WebFluxSseClientTransport transport = WebFluxSseClientTransport
			.builder(WebClient.builder().baseUrl("http://127.0.0.1:8080").exchangeFunction(fatalExchange))
			.build();

		StepVerifier.create(transport.eventStream())
			.expectErrorSatisfies(ex -> assertThat(ex).isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("fatal protocol error"))
			.verify(Duration.ofSeconds(5));

		assertThat(attempts.get()).isEqualTo(1);
	}

	@Test
	void recoversWhenServerReconnectsBeforeExhaustingRetries() {
		AtomicInteger attempts = new AtomicInteger();
		String endpointBody = "event: endpoint\ndata: /message\n\n";

		ExchangeFunction flakyExchange = request -> {
			if (attempts.incrementAndGet() <= 2) {
				return Mono.error(new IOException("transient reset"));
			}
			ClientResponse response = ClientResponse.create(HttpStatus.OK)
				.header("Content-Type", MediaType.TEXT_EVENT_STREAM_VALUE)
				.body(endpointBody)
				.build();
			return Mono.just(response);
		};

		WebFluxSseClientTransport transport = WebFluxSseClientTransport
			.builder(WebClient.builder().baseUrl("http://127.0.0.1:8080").exchangeFunction(flakyExchange))
			.jsonMapper(McpJsonDefaults.getMapper())
			.retryBackoff(Duration.ofMillis(10), Duration.ofMillis(40))
			.build();

		StepVerifier.create(transport.eventStream().take(1)).assertNext(event -> {
			assertThat(event.event()).isEqualTo("endpoint");
			assertThat(event.data()).isEqualTo("/message");
		}).verifyComplete();

		assertThat(attempts.get()).isEqualTo(3);
	}

	@Test
	void truncatedChunkedSseStreamDoesNotLoopUnboundedly() throws Exception {
		AtomicInteger connections = new AtomicInteger();
		try (ServerSocket serverSocket = new ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))) {
			Thread acceptor = new Thread(() -> {
				while (!serverSocket.isClosed()) {
					try (Socket socket = serverSocket.accept()) {
						int n = connections.incrementAndGet();
						socket.getInputStream().read(new byte[4096]);
						if (n >= 20) {
							socket.getOutputStream()
								.write("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n"
									.getBytes(StandardCharsets.UTF_8));
							socket.getOutputStream().flush();
							return;
						}
						String event = "event: endpoint\ndata: /message\n\n";
						String response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
								+ "Transfer-Encoding: chunked\r\n\r\n" + Integer.toHexString(event.length()) + "\r\n"
								+ event + "\r\n";
						OutputStream out = socket.getOutputStream();
						out.write(response.getBytes(StandardCharsets.UTF_8));
						out.flush();
						// Close abruptly without terminating chunk to trigger IOException
						// after endpoint event
					}
					catch (Exception ignored) {
						// Server socket closed
					}
				}
			});
			acceptor.setDaemon(true);
			acceptor.start();

			WebFluxSseClientTransport transport = WebFluxSseClientTransport
				.builder(WebClient.builder().baseUrl("http://127.0.0.1:" + serverSocket.getLocalPort()))
				.retryBackoff(Duration.ofMillis(10), Duration.ofMillis(40))
				.build();

			try {
				Flux<ServerSentEvent<String>> stream = transport.eventStream();
				StepVerifier.create(stream)
					.thenConsumeWhile(event -> "endpoint".equals(event.event()))
					.expectError(IOException.class)
					.verify(Duration.ofSeconds(10));
				assertThat(connections.get()).isEqualTo(6);
			}
			finally {
				transport.closeGracefully().block(Duration.ofSeconds(2));
			}
		}
	}

}
