/*
 * Copyright and licensing information for this source code can be found in
 * the NOTICE and LICENSE files distributed with this project.
 */

package org.springframework.ai.vectorstore.pgvector;

import java.sql.Array;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import com.pgvector.PGvector;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.ArgumentCaptor;
import org.mockito.ArgumentMatchers;
import org.postgresql.util.PGobject;

import org.springframework.ai.document.Document;
import org.springframework.ai.document.DocumentMetadata;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.vectorstore.EmbeddedDocument;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.FilterExpressionTextParser;
import org.springframework.ai.vectorstore.pgvector.PgVectorStore.PgDistanceType;
import org.springframework.ai.vectorstore.pgvector.PgVectorStore.PgIdType;
import org.springframework.dao.DataAccessResourceFailureException;
import org.springframework.jdbc.core.BatchPreparedStatementSetter;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.PreparedStatementCallback;
import org.springframework.jdbc.core.RowMapper;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;
import static org.assertj.core.api.Assertions.assertThatNoException;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.contains;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.only;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * @author Muthukumaran Navaneethakrishnan
 * @author Soby Chacko
 * @author Minju Kim
 */
public class PgVectorStoreTests {

	@ParameterizedTest(name = "{0} - Verifies valid Table name")
	@CsvSource({
			// Standard valid cases
			"customvectorstore, true", "user_data, true", "test123, true", "valid_table_name, true",

			// Edge cases
			"'', false", // Empty string
			"   , false", // Spaces only
			"custom vector store, false", // Spaces in name
			"customvectorstore;, false", // Semicolon appended
			"customvectorstore--, false", // SQL comment appended
			"drop table users;, false", // SQL command as a name
			"customvectorstore;drop table users;, false", // Valid name followed by
			// command
			"customvectorstore#, false", // Hash character included
			"customvectorstore$, false", // Dollar sign included
			"1, false", // Numeric only
			"customvectorstore or 1=1, false", // SQL Injection attempt
			"customvectorstore;--, false", // Ending with comment
			"custom_vector_store; DROP TABLE users;, false", // Injection with valid part
			"'customvectorstore\u0000', false", // Null byte included
			"'customvectorstore\n', false", // Newline character
			"12345678901234567890123456789012345678901234567890123456789012345, false" // More
	// than
	// 64
	// characters
	})
	void isValidTable(String tableName, Boolean expected) {
		assertThat(PgVectorSchemaValidator.isValidNameForDatabaseObject(tableName)).isEqualTo(expected);
	}

	@Test
	void invalidTableNameIsRejectedBeforeAnySqlReachesTheDatabase() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);

		// Names are interpolated into the initialization SQL, reject them before it runs
		var vectorStore = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.vectorTableName("vector_store; DROP TABLE users;")
			.dimensions(1024)
			.initializeSchema(true)
			.vectorTableValidationsEnabled(true)
			.build();

		assertThatIllegalArgumentException().isThrownBy(vectorStore::afterPropertiesSet);
		verify(jdbcTemplate, never()).execute(anyString());
	}

	@Test
	void invalidContentFieldNameIsRejectedBeforeAnySqlReachesTheDatabase() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);

		assertThatIllegalArgumentException().isThrownBy(() -> PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.contentFieldName("content; DROP TABLE users;")
			.build());
	}

	@Test
	void customColumnNamesAreUsedInUpsertAndSimilaritySearchSql() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.dimensions()).thenReturn(3);
		when(embeddingModel.embed(anyString())).thenReturn(new float[] { 0.1f, 0.2f, 0.3f });
		when(jdbcTemplate.query(anyString(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.contentFieldName("body")
			.metadataFieldName("meta")
			.embeddingFieldName("vec")
			.build();

		store.doAdd(List.of(new Document("foo")));

		var upsertSqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).batchUpdate(upsertSqlCaptor.capture(), any(BatchPreparedStatementSetter.class));
		assertThat(upsertSqlCaptor.getValue()).contains("body", "meta", "vec").doesNotContain("content", "embedding");

		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var searchSqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).query(searchSqlCaptor.capture(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(),
				any(), any());
		assertThat(searchSqlCaptor.getValue()).contains("vec").doesNotContain("embedding <");
	}

	@Test
	void customMetadataColumnNameIsUsedInFilteredSimilaritySearch() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.embed(anyString())).thenReturn(new float[] { 0.1f, 0.2f, 0.3f });
		when(jdbcTemplate.query(anyString(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).metadataFieldName("meta").build();

		store.doSimilaritySearch(SearchRequest.builder()
			.query("hello")
			.topK(5)
			.similarityThresholdAll()
			.filterExpression("author == 'jane'")
			.build());

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).query(sqlCaptor.capture(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(),
				any(), any());
		assertThat(sqlCaptor.getValue()).contains("meta::jsonb @@").doesNotContain("metadata");
	}

	@Test
	void upsertReadsVectorSizeFromCustomEmbeddingColumn() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(jdbcTemplate.queryForList(anyString(), eq(Integer.class), any(), any(), any())).thenReturn(List.of(3));

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).embeddingFieldName("Vec").build();

		store.doUpsert(List.of(new EmbeddedDocument(new Document("foo"), new float[] { 0.1f, 0.2f, 0.3f })));

		verify(jdbcTemplate).queryForList(anyString(), eq(Integer.class), eq("public"), eq("vector_store"), eq("vec"));
		verify(jdbcTemplate).batchUpdate(anyString(), any(BatchPreparedStatementSetter.class));
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void failedSchemaReadLeavesTheSizeUnknownAndIsRetried() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(jdbcTemplate.queryForList(anyString(), eq(Integer.class), any(), any(), any()))
			.thenThrow(new DataAccessResourceFailureException("connection lost"))
			.thenReturn(List.of(4));
		when(jdbcTemplate.query(anyString(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(), any(), any()))
			.thenReturn(List.of());
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();
		var request = SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build();

		// The lookup fails, so the size is unknown and the check is left to Postgres
		// instead of being made against a guess from the model
		assertThatNoException().isThrownBy(() -> store.doSimilaritySearch(new float[] { 0.1f, 0.2f, 0.3f }, request));

		// Once the table can be read again the real size applies
		assertThatIllegalArgumentException()
			.isThrownBy(() -> store.doSimilaritySearch(new float[] { 0.1f, 0.2f, 0.3f }, request))
			.withMessageContaining("dimension 3")
			.withMessageContaining("dimension 4");
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void columnWithoutDeclaredSizeIsNotCheckedAgainstTheModel() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.dimensions()).thenReturn(3);
		// atttypmod is -1 for a column declared as plain vector
		when(jdbcTemplate.queryForList(anyString(), eq(Integer.class), any(), any(), any())).thenReturn(List.of(-1));
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		store.doUpsert(List.of(new EmbeddedDocument(new Document("foo"), new float[] { 0.1f, 0.2f, 0.3f, 0.4f })));
		store.doUpsert(List.of(new EmbeddedDocument(new Document("bar"), new float[] { 0.1f, 0.2f, 0.3f, 0.4f })));

		verify(jdbcTemplate, times(2)).batchUpdate(anyString(), any(BatchPreparedStatementSetter.class));
		// Known to be unconstrained after the first lookup, so it is not read again
		verify(jdbcTemplate, times(1)).queryForList(anyString(), eq(Integer.class), any(), any(), any());
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void missingTableLeavesTheSizeUnknownInsteadOfAskingTheModel() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(jdbcTemplate.queryForList(anyString(), eq(Integer.class), any(), any(), any())).thenReturn(List.of());
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		store.doUpsert(List.of(new EmbeddedDocument(new Document("foo"), new float[] { 0.1f, 0.2f, 0.3f })));

		verify(jdbcTemplate).batchUpdate(anyString(), any(BatchPreparedStatementSetter.class));
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void initializingOverAnExistingTableDoesNotAskTheModel() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(jdbcTemplate.queryForObject(anyString(), eq(Integer.class), any(), any())).thenReturn(1);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).initializeSchema(true).build();

		store.afterPropertiesSet();

		verify(jdbcTemplate, never()).execute(contains("CREATE TABLE"));
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void initializingCreatesTheTableWithTheModelSizeAndThenChecksAgainstIt() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.dimensions()).thenReturn(3);
		when(jdbcTemplate.queryForObject(anyString(), eq(Integer.class), any(), any()))
			.thenThrow(new DataAccessResourceFailureException("no such table"));
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).initializeSchema(true).build();

		store.afterPropertiesSet();

		verify(jdbcTemplate).execute(contains("vector(3)"));
		// The table was just created with this size, so there is nothing to read back
		assertThatIllegalArgumentException().isThrownBy(
				() -> store.doUpsert(List.of(new EmbeddedDocument(new Document("foo"), new float[] { 0.1f, 0.2f }))));
		verify(jdbcTemplate, never()).queryForList(anyString(), eq(Integer.class), any(), any(), any());
	}

	@Test
	void customMetadataColumnNameIsUsedInDeleteByFilter() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).metadataFieldName("meta").build();

		store.doDelete(
				new Filter.Expression(Filter.ExpressionType.EQ, new Filter.Key("author"), new Filter.Value("jane")));

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).update(sqlCaptor.capture());
		assertThat(sqlCaptor.getValue()).contains("meta::jsonb @@").doesNotContain("metadata");
	}

	@Test
	@SuppressWarnings("unchecked")
	void rowMapperUsesCustomContentAndMetadataColumnNames() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		ArgumentCaptor<RowMapper<Document>> rowMapperCaptor = ArgumentCaptor.forClass(RowMapper.class);
		when(jdbcTemplate.query(anyString(), rowMapperCaptor.capture(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.contentFieldName("body")
			.metadataFieldName("meta")
			.build();
		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).query(sqlCaptor.capture(), rowMapperCaptor.capture(), any(), any(), any(), any());
		assertThat(sqlCaptor.getValue()).startsWith("SELECT id, body, meta, ")
			.doesNotContain("SELECT *")
			.doesNotContain("content")
			.doesNotContain("metadata");

		var pgMetadata = new PGobject();
		pgMetadata.setType("json");
		pgMetadata.setValue("{\"author\": \"jane\"}");

		var resultSet = mock(ResultSet.class);
		when(resultSet.getString(1)).thenReturn("doc-1");
		when(resultSet.getString(2)).thenReturn("hello world");
		when(resultSet.getObject(3, PGobject.class)).thenReturn(pgMetadata);
		when(resultSet.getFloat(4)).thenReturn(0.42f);

		Document document = rowMapperCaptor.getValue().mapRow(resultSet, 0);

		assertThat(document.getId()).isEqualTo("doc-1");
		assertThat(document.getText()).isEqualTo("hello world");
		assertThat(document.getMetadata()).containsEntry("author", "jane");
	}

	@Test
	void shouldAddDocumentsInBatchesAndEmbedOnce() {
		// Given
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var pgVectorStore = PgVectorStore.builder(jdbcTemplate, embeddingModel).maxDocumentBatchSize(1000).build();

		// Testing with 9989 documents
		var documents = Collections.nCopies(9989, new Document("foo"));

		// When
		pgVectorStore.doAdd(documents);

		// Then
		verify(embeddingModel, only()).embed(eq(documents), any(), any());

		var batchUpdateCaptor = ArgumentCaptor.forClass(BatchPreparedStatementSetter.class);
		verify(jdbcTemplate, times(10)).batchUpdate(anyString(), batchUpdateCaptor.capture());

		assertThat(batchUpdateCaptor.getAllValues()).hasSize(10)
			.allSatisfy(BatchPreparedStatementSetter::getBatchSize)
			.satisfies(batches -> {
				for (int i = 0; i < 9; i++) {
					assertThat(batches.get(i).getBatchSize()).as("Batch at index %d should have size 10", i)
						.isEqualTo(1000);
				}
				assertThat(batches.get(9).getBatchSize()).as("Last batch should have size 989").isEqualTo(989);
			});
	}

	@Test
	void doAddPairsEmbeddingsPositionallyAcrossBatchesAndWithDuplicates() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var docA = new Document("dup-id", "same", Map.of("k", "a"));
		var docB = new Document("other-id", "other", Map.of("k", "b"));
		var documents = List.of(docA, docA, docB);
		var emb0 = new float[] { 1.0f, 0.0f, 0.0f };
		var emb1 = new float[] { 0.0f, 1.0f, 0.0f };
		var emb2 = new float[] { 0.0f, 0.0f, 1.0f };
		when(embeddingModel.embed(eq(documents), any(), any())).thenReturn(List.of(emb0, emb1, emb2));

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.idType(PgIdType.TEXT)
			.maxDocumentBatchSize(2)
			.build();

		store.doAdd(documents);

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		var setterCaptor = ArgumentCaptor.forClass(BatchPreparedStatementSetter.class);
		verify(jdbcTemplate, times(2)).batchUpdate(sqlCaptor.capture(), setterCaptor.capture());

		String expectedSql = "INSERT INTO public.vector_store (id, content, metadata, embedding) "
				+ "VALUES (?, ?, ?::jsonb, ?) "
				+ "ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, metadata = EXCLUDED.metadata, "
				+ "embedding = EXCLUDED.embedding";
		assertThat(sqlCaptor.getAllValues()).containsExactly(expectedSql, expectedSql);

		var ps0 = mock(PreparedStatement.class);
		setterCaptor.getAllValues().get(0).setValues(ps0, 0);
		verify(ps0).setString(1, "dup-id");
		verify(ps0).setString(2, "same");
		verify(ps0).setString(3, "{\"k\":\"a\"}");
		verify(ps0).setObject(4, new PGvector(emb0));
		verify(ps0, never()).setObject(eq(5), any());
		verify(ps0, never()).setString(eq(5), anyString());

		var ps1 = mock(PreparedStatement.class);
		setterCaptor.getAllValues().get(0).setValues(ps1, 1);
		verify(ps1).setString(1, "dup-id");
		verify(ps1).setString(2, "same");
		verify(ps1).setString(3, "{\"k\":\"a\"}");
		verify(ps1).setObject(4, new PGvector(emb1));
		verify(ps1, never()).setObject(eq(5), any());
		verify(ps1, never()).setString(eq(5), anyString());

		var ps2 = mock(PreparedStatement.class);
		setterCaptor.getAllValues().get(1).setValues(ps2, 0);
		verify(ps2).setString(1, "other-id");
		verify(ps2).setString(2, "other");
		verify(ps2).setString(3, "{\"k\":\"b\"}");
		verify(ps2).setObject(4, new PGvector(emb2));
		verify(ps2, never()).setObject(eq(5), any());
		verify(ps2, never()).setString(eq(5), anyString());
	}

	@Test
	void doUpsertUsesExcludedColumnsAndFourBindParameters() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).idType(PgIdType.TEXT).dimensions(3).build();
		var embedding = new float[] { 0.25f, 0.5f, 0.75f };

		store.doUpsert(List.of(new EmbeddedDocument(new Document("doc-1", "hello", Map.of("k", "v")), embedding)));

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		var setterCaptor = ArgumentCaptor.forClass(BatchPreparedStatementSetter.class);
		verify(jdbcTemplate).batchUpdate(sqlCaptor.capture(), setterCaptor.capture());
		assertThat(sqlCaptor.getValue())
			.contains("ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, metadata = EXCLUDED.metadata, "
					+ "embedding = EXCLUDED.embedding")
			.doesNotContain("= ?::jsonb ,");

		var ps = mock(PreparedStatement.class);
		setterCaptor.getValue().setValues(ps, 0);
		verify(ps).setString(1, "doc-1");
		verify(ps).setString(2, "hello");
		verify(ps).setString(3, "{\"k\":\"v\"}");
		verify(ps).setObject(4, new PGvector(embedding));
		verify(ps, never()).setObject(eq(5), any());
		verify(ps, never()).setObject(eq(6), any());
		verify(ps, never()).setObject(eq(7), any());
		verify(ps, never()).setString(eq(5), anyString());
		verify(ps, never()).setString(eq(6), anyString());
		verify(ps, never()).setString(eq(7), anyString());
	}

	@ParameterizedTest
	@EnumSource(PgDistanceType.class)
	void similaritySearchSelectsExplicitColumnsAndPreservesLegacyTemplate(PgDistanceType distanceType) {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.embed(anyString())).thenReturn(new float[] { 0.1f, 0.2f, 0.3f });
		when(jdbcTemplate.query(anyString(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).distanceType(distanceType).build();
		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).query(sqlCaptor.capture(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(),
				any(), any());
		assertThat(sqlCaptor.getValue()).startsWith("SELECT id, content, metadata, ")
			.contains(" AS distance FROM public.vector_store WHERE ")
			.contains(distanceType.operator)
			.doesNotContain("SELECT *");
		assertThat(String.format(distanceType.similaritySearchSqlTemplate, "embedding", "public.vector_store", ""))
			.startsWith("SELECT *, ");
	}

	@ParameterizedTest
	@EnumSource(PgIdType.class)
	@SuppressWarnings("unchecked")
	void doDeleteUsesChunkedPgArrayForAllIdTypes(PgIdType idType) throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).idType(idType).maxDocumentBatchSize(2).build();

		List<String> ids = switch (idType) {
			case UUID -> List.of("00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002",
					"00000000-0000-0000-0000-000000000003");
			case TEXT -> List.of("id-1", "id-2", "id-3");
			case INTEGER, SERIAL, BIGSERIAL -> List.of("1", "2", "3");
		};
		String expectedPgType = switch (idType) {
			case UUID -> "uuid";
			case TEXT -> "text";
			case INTEGER, SERIAL -> "int4";
			case BIGSERIAL -> "int8";
		};
		Object[] expectedFirstBatch = switch (idType) {
			case UUID -> new Object[] { UUID.fromString(ids.get(0)), UUID.fromString(ids.get(1)) };
			case TEXT -> new Object[] { "id-1", "id-2" };
			case INTEGER, SERIAL -> new Object[] { 1, 2 };
			case BIGSERIAL -> new Object[] { 1L, 2L };
		};

		var firstArray = mock(Array.class);
		var secondArray = mock(Array.class);
		var connection = mock(Connection.class);
		when(connection.createArrayOf(eq(expectedPgType), any(Object[].class))).thenReturn(firstArray, secondArray);
		var ps = mock(PreparedStatement.class);
		when(ps.getConnection()).thenReturn(connection);
		when(ps.executeUpdate()).thenReturn(2, 1);
		when(jdbcTemplate.execute(eq("DELETE FROM public.vector_store WHERE id = ANY(?)"),
				any(PreparedStatementCallback.class)))
			.thenAnswer(invocation -> {
				PreparedStatementCallback<Integer> callback = invocation.getArgument(1);
				return callback.doInPreparedStatement(ps);
			});

		store.doDelete(ids);

		var arrayArgsCaptor = ArgumentCaptor.forClass(Object[].class);
		verify(connection, times(2)).createArrayOf(eq(expectedPgType), arrayArgsCaptor.capture());
		assertThat(arrayArgsCaptor.getAllValues().get(0)).containsExactly(expectedFirstBatch);
		assertThat(arrayArgsCaptor.getAllValues().get(1)).hasSize(1);
		verify(ps).setArray(1, firstArray);
		verify(ps).setArray(1, secondArray);
		verify(ps, times(2)).executeUpdate();
		verify(firstArray).free();
		verify(secondArray).free();
	}

	@Test
	void doDeleteSkipsNullAndEmptyIdLists() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		store.doDelete((List<String>) null);
		store.doDelete(List.of());

		verifyNoInteractions(jdbcTemplate);
	}

	@Test
	void deleteByFilterDoublesSingleQuotesWhenMetadataKeyContainsApostrophe() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		var expression = new Filter.Expression(Filter.ExpressionType.EQ, new Filter.Key("O'Brien"),
				new Filter.Value("n"));

		store.doDelete(expression);

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).update(sqlCaptor.capture());
		assertThat(sqlCaptor.getValue()).contains("O''Brien");
		assertThat(sqlCaptor.getValue()).contains("$.\"" + "O''Brien\" == \"n\"");
	}

	@Test
	void deleteByFilterDoublesSingleQuotesWhenStringValueContainsApostrophe() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		var expression = new Filter.Expression(Filter.ExpressionType.EQ, new Filter.Key("author"),
				new Filter.Value("O'Connor"));

		store.doDelete(expression);

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).update(sqlCaptor.capture());
		assertThat(sqlCaptor.getValue()).contains("O''Connor");
	}

	@Test
	void deleteByFilterFromTextParserDoublesSingleQuotesForQuotedKeyWithApostrophe() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		var expression = new FilterExpressionTextParser().parse("\"vendor\" == \"ACME's\"");

		store.doDelete(expression);

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).update(sqlCaptor.capture());
		assertThat(sqlCaptor.getValue()).contains("ACME''s");
	}

	@Test
	void similaritySearchDoublesSingleQuotesInsideJsonPathSqlLiteral() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		when(embeddingModel.dimensions()).thenReturn(3);
		when(embeddingModel.embed(anyString())).thenReturn(new float[] { 0.1f, 0.2f, 0.3f });
		when(jdbcTemplate.query(anyString(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();

		var expression = new FilterExpressionTextParser().parse("\"O'Brien\" == 'x'");
		var request = SearchRequest.builder()
			.query("hello")
			.topK(5)
			.similarityThresholdAll()
			.filterExpression(expression)
			.build();

		store.doSimilaritySearch(request);

		var sqlCaptor = ArgumentCaptor.forClass(String.class);
		verify(jdbcTemplate).query(sqlCaptor.capture(), ArgumentMatchers.<RowMapper<Document>>any(), any(), any(),
				any(), any());
		assertThat(sqlCaptor.getValue()).contains("metadata::jsonb @@ '");
		assertThat(sqlCaptor.getValue()).contains("O''Brien");
	}

	@Test
	@SuppressWarnings("unchecked")
	void rowMapperSkipsDistanceMetadataWhenUserAlreadyUsesThatKey() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		ArgumentCaptor<RowMapper<Document>> rowMapperCaptor = ArgumentCaptor.forClass(RowMapper.class);
		when(jdbcTemplate.query(anyString(), rowMapperCaptor.capture(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();
		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var pgMetadata = new PGobject();
		pgMetadata.setType("json");
		pgMetadata.setValue("{\"distance\": \"12.5 miles from depot\"}");

		var resultSet = mock(ResultSet.class);
		when(resultSet.getString(1)).thenReturn("doc-1");
		when(resultSet.getString(2)).thenReturn("hello world");
		when(resultSet.getObject(3, PGobject.class)).thenReturn(pgMetadata);
		when(resultSet.getFloat(4)).thenReturn(0.42f);

		Document document = rowMapperCaptor.getValue().mapRow(resultSet, 0);

		assertThat(document.getMetadata()).containsEntry(DocumentMetadata.DISTANCE.value(), "12.5 miles from depot");
		assertThat(document.getScore()).isEqualTo(1.0 - 0.42f);
	}

	@Test
	@SuppressWarnings("unchecked")
	void rowMapperAddsDistanceMetadataWhenAbsent() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		ArgumentCaptor<RowMapper<Document>> rowMapperCaptor = ArgumentCaptor.forClass(RowMapper.class);
		when(jdbcTemplate.query(anyString(), rowMapperCaptor.capture(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();
		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var pgMetadata = new PGobject();
		pgMetadata.setType("json");
		pgMetadata.setValue("{\"author\": \"jane\"}");

		var resultSet = mock(ResultSet.class);
		when(resultSet.getString(1)).thenReturn("doc-1");
		when(resultSet.getString(2)).thenReturn("hello world");
		when(resultSet.getObject(3, PGobject.class)).thenReturn(pgMetadata);
		when(resultSet.getFloat(4)).thenReturn(0.42f);

		Document document = rowMapperCaptor.getValue().mapRow(resultSet, 0);

		assertThat(document.getMetadata()).containsEntry(DocumentMetadata.DISTANCE.value(), 0.42f);
	}

	@Test
	@SuppressWarnings("unchecked")
	void rowMapperHandlesNullMetadata() throws Exception {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		ArgumentCaptor<RowMapper<Document>> rowMapperCaptor = ArgumentCaptor.forClass(RowMapper.class);
		when(jdbcTemplate.query(anyString(), rowMapperCaptor.capture(), any(), any(), any(), any()))
			.thenReturn(List.of());

		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel).build();
		store.doSimilaritySearch(SearchRequest.builder().query("hello").topK(5).similarityThresholdAll().build());

		var nullObjectRs = mock(ResultSet.class);
		when(nullObjectRs.getString(1)).thenReturn("doc-1");
		when(nullObjectRs.getString(2)).thenReturn("hello");
		when(nullObjectRs.getObject(3, PGobject.class)).thenReturn(null);
		when(nullObjectRs.getFloat(4)).thenReturn(0.25f);

		Document docFromNullObj = rowMapperCaptor.getValue().mapRow(nullObjectRs, 0);
		assertThat(docFromNullObj.getMetadata()).containsEntry(DocumentMetadata.DISTANCE.value(), 0.25f);

		var emptyPgObject = new PGobject();
		emptyPgObject.setType("json");
		emptyPgObject.setValue(null);
		var nullValueRs = mock(ResultSet.class);
		when(nullValueRs.getString(1)).thenReturn("doc-2");
		when(nullValueRs.getString(2)).thenReturn("world");
		when(nullValueRs.getObject(3, PGobject.class)).thenReturn(emptyPgObject);
		when(nullValueRs.getFloat(4)).thenReturn(0.5f);

		Document docFromNullVal = rowMapperCaptor.getValue().mapRow(nullValueRs, 0);
		assertThat(docFromNullVal.getMetadata()).containsEntry(DocumentMetadata.DISTANCE.value(), 0.5f);
	}

	@ParameterizedTest(name = "initializeSchema={0}")
	@ValueSource(booleans = { false, true })
	void schemaValidationWithoutConfiguredDimensionsAcceptsTheExistingTable(boolean initializeSchema) {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		mockExistingVectorTable(jdbcTemplate, 1536);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.initializeSchema(initializeSchema)
			.vectorTableValidationsEnabled(true)
			.build();

		// No size was configured, so the size of the existing column is not checked
		assertThatNoException().isThrownBy(store::afterPropertiesSet);
		verify(embeddingModel, never()).dimensions();
	}

	@Test
	void schemaValidationRejectsConfiguredDimensionsThatDoNotMatchTheTable() {
		var jdbcTemplate = mock(JdbcTemplate.class);
		var embeddingModel = mock(EmbeddingModel.class);
		mockExistingVectorTable(jdbcTemplate, 1536);
		var store = PgVectorStore.builder(jdbcTemplate, embeddingModel)
			.dimensions(768)
			.vectorTableValidationsEnabled(true)
			.build();

		assertThatIllegalStateException().isThrownBy(store::afterPropertiesSet)
			.withMessageContaining("Actual vector dimensions is 1536, required vector dimensions is 768");
	}

	private static void mockExistingVectorTable(JdbcTemplate jdbcTemplate, int dimensions) {
		when(jdbcTemplate.queryForObject(contains("information_schema.tables"), eq(Integer.class), any(), any()))
			.thenReturn(1);
		when(jdbcTemplate.queryForList(contains("information_schema.columns"), any(Object[].class)))
			.thenReturn(List.of(Map.of("column_name", "id"), Map.of("column_name", "content"),
					Map.of("column_name", "metadata"), Map.of("column_name", "embedding")));
		when(jdbcTemplate.queryForObject(contains("atttypmod"), eq(Integer.class), any(), any(), any()))
			.thenReturn(dimensions);
	}

}
