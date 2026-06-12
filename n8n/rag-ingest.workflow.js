// RAG Ingest workflow (n8n Workflow SDK source)
// Live workflow id: lBRBCJZRi1hrqQEu on https://n8n.markjohnignacio.com
// Production webhook: POST https://n8n.markjohnignacio.com/webhook/rag-ingest
//
// Receives { chunks: [{ chunk_id, doc_id, text }] }, embeds each chunk with
// HuggingFace Inference (all-MiniLM-L6-v2, hf-inference provider) and upserts
// into the Postgres pgvector table `rag_dual_chunks`. The table is cleared first
// so re-ingest is idempotent. Built/validated/created via the n8n-mcp tooling.

import { workflow, trigger, node, vectorStore, embeddings, documentLoader, expr, newCredential } from '@n8n/workflow-sdk';

const hook = trigger({
  type: 'n8n-nodes-base.webhook',
  version: 2.1,
  config: { name: 'Ingest Webhook', parameters: { httpMethod: 'POST', path: 'rag-ingest', responseMode: 'responseNode' }, position: [240, 300] }
});

const resetTable = node({
  type: 'n8n-nodes-base.postgres',
  version: 2.6,
  config: {
    name: 'Reset Table',
    parameters: { resource: 'database', operation: 'executeQuery', query: 'DELETE FROM rag_dual_chunks;' },
    credentials: { postgres: newCredential('Postgres account') },
    onError: 'continueRegularOutput',
    position: [460, 300]
  }
});

const fanOut = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Fan Out Chunks', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: `return $('Ingest Webhook').first().json.body.chunks.map(function(c){ return { json: { text: c.text, doc_id: c.doc_id, chunk_id: c.chunk_id } }; });` }, position: [680, 300] }
});

const hfEmbeddings = embeddings({
  type: '@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference',
  version: 1,
  config: { name: 'HF Embeddings', parameters: { modelName: 'sentence-transformers/all-MiniLM-L6-v2', options: { provider: 'hf-inference' } }, credentials: { huggingFaceApi: newCredential('HuggingFaceApi account') }, position: [680, 480] }
});

const dataLoader = documentLoader({
  type: '@n8n/n8n-nodes-langchain.documentDefaultDataLoader',
  version: 1.1,
  config: { name: 'Chunk Loader', parameters: { dataType: 'json', jsonMode: 'expressionData', jsonData: expr('={{ $json.text }}'), textSplittingMode: 'simple', options: { metadata: { metadataValues: [ { name: 'doc_id', value: expr('={{ $json.doc_id }}') }, { name: 'chunk_id', value: expr('={{ $json.chunk_id }}') } ] } } }, position: [900, 480] }
});

const pgInsert = vectorStore({
  type: '@n8n/n8n-nodes-langchain.vectorStorePGVector',
  version: 1.3,
  config: { name: 'PGVector Insert', parameters: { mode: 'insert', tableName: 'rag_dual_chunks' }, credentials: { postgres: newCredential('Postgres account') }, subnodes: { embedding: hfEmbeddings, documentLoader: dataLoader }, position: [900, 300] }
});

const respond = node({
  type: 'n8n-nodes-base.respondToWebhook',
  version: 1.5,
  config: { name: 'Respond', parameters: { respondWith: 'json', responseBody: expr("={{ { inserted: $('Fan Out Chunks').all().length } }}") }, position: [1120, 300] }
});

export default workflow('rag-ingest', 'RAG Ingest (pgvector)')
  .add(hook)
  .to(resetTable)
  .to(fanOut)
  .to(pgInsert)
  .to(respond);
