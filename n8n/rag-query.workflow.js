// RAG Query workflow (n8n Workflow SDK source)
// Live workflow id: UBhpnDGwBLNh8LgT on https://n8n.markjohnignacio.com
// Production webhook: POST https://n8n.markjohnignacio.com/webhook/rag-query
//
// Receives { question, k }, retrieves top-k chunks from the Postgres pgvector
// table `rag_dual_chunks` (HF all-MiniLM-L6-v2 embeddings, cosine), builds the
// SAME cited prompt as the Python backend (src/generate.py), calls Claude
// Sonnet 4.6 over HTTP, and returns the shared eval contract:
//   { answer, citations, retrieved:[{doc_id,chunk_id,score,text}], usage }
//
// NOTE: the "Call Claude" HTTP Request node uses the generic httpHeaderAuth
// credential "Anthropic API Key" (n8n-mcp cannot attach credentials to HTTP
// Request nodes, so this must be selected once in the n8n UI).

import { workflow, trigger, node, vectorStore, embeddings, expr, newCredential } from '@n8n/workflow-sdk';

const qHook = trigger({
  type: 'n8n-nodes-base.webhook',
  version: 2.1,
  config: { name: 'Query Webhook', parameters: { httpMethod: 'POST', path: 'rag-query', responseMode: 'responseNode' }, position: [240, 300] }
});

const qEmbeddings = embeddings({
  type: '@n8n/n8n-nodes-langchain.embeddingsHuggingFaceInference',
  version: 1,
  config: { name: 'HF Embeddings', parameters: { modelName: 'sentence-transformers/all-MiniLM-L6-v2', options: { provider: 'hf-inference' } }, credentials: { huggingFaceApi: newCredential('HuggingFaceApi account') }, position: [460, 480] }
});

const pgLoad = vectorStore({
  type: '@n8n/n8n-nodes-langchain.vectorStorePGVector',
  version: 1.3,
  config: {
    name: 'Retrieve (PGVector)',
    parameters: { mode: 'load', tableName: 'rag_dual_chunks', prompt: expr('={{ $json.body.question }}'), topK: expr('={{ $json.body.k || 5 }}'), includeDocumentMetadata: true, options: { distanceStrategy: 'cosine' } },
    credentials: { postgres: newCredential('Postgres account') },
    subnodes: { embedding: qEmbeddings },
    position: [460, 300]
  }
});

const buildReq = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Build Claude Request', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: `var items = $input.all();
var retrieved = items.map(function(it){
  var j = it.json;
  var doc = j.document || j;
  var meta = (doc && doc.metadata) || j.metadata || {};
  return {
    doc_id: (meta.doc_id != null ? meta.doc_id : null),
    chunk_id: (meta.chunk_id != null ? meta.chunk_id : null),
    score: (j.score != null ? j.score : (doc.score != null ? doc.score : null)),
    text: (doc.pageContent != null ? doc.pageContent : (j.pageContent != null ? j.pageContent : (j.text || "")))
  };
});
var NL = String.fromCharCode(10);
var ctx = retrieved.map(function(r,i){ return "[" + (i+1) + "] (doc_id: " + r.doc_id + ")" + NL + r.text; }).join(NL + NL);
var question = $('Query Webhook').first().json.body.question;
var SYSTEM = "You are Northwind's billing-operations assistant. Answer ONLY using the numbered context blocks provided." + NL + "Rules:" + NL + "- After each fact, cite its source by writing the document's doc_id in square brackets, for example [refund-policy]. Use the exact value shown after 'doc_id:' in the block header, not the literal word 'doc_id'." + NL + "- If the context does not contain the answer, reply EXACTLY with this sentence and nothing else: I don't have information about that in the provided documents." + NL + "- Never use outside knowledge. Never guess.";
var content = "Context:" + NL + ctx + NL + NL + "Question: " + question;
return [{ json: { retrieved: retrieved, anthropic: { model: "claude-sonnet-4-6", max_tokens: 512, system: SYSTEM, messages: [{ role: "user", content: content }] } } }];` }, position: [680, 300] }
});

const callClaude = node({
  type: 'n8n-nodes-base.httpRequest',
  version: 4.4,
  config: {
    name: 'Call Claude',
    parameters: {
      method: 'POST',
      url: 'https://api.anthropic.com/v1/messages',
      authentication: 'genericCredentialType',
      genericAuthType: 'httpHeaderAuth',
      sendHeaders: true,
      specifyHeaders: 'keypair',
      headerParameters: { parameters: [ { name: 'anthropic-version', value: '2023-06-01' } ] },
      sendBody: true,
      contentType: 'json',
      specifyBody: 'json',
      jsonBody: {
        model: expr('={{ $json.anthropic.model }}'),
        max_tokens: expr('={{ $json.anthropic.max_tokens }}'),
        system: expr('={{ $json.anthropic.system }}'),
        messages: expr('={{ $json.anthropic.messages }}')
      }
    },
    credentials: { httpHeaderAuth: newCredential('Anthropic API Key') },
    position: [900, 300]
  }
});

const parse = node({
  type: 'n8n-nodes-base.code',
  version: 2,
  config: { name: 'Parse Response', parameters: { mode: 'runOnceForAllItems', language: 'javaScript', jsCode: `var prep = $('Build Claude Request').first().json;
var resp = $input.first().json;
var blocks = resp.content || [];
var textBlock = null;
for (var i = 0; i < blocks.length; i++){ if (blocks[i].type === "text"){ textBlock = blocks[i]; break; } }
var answer = (textBlock && textBlock.text) || "";
var valid = {};
prep.retrieved.forEach(function(r){ if (r.doc_id != null) valid[r.doc_id] = true; });
var citations = [];
var seen = {};
var parts = answer.split("[");
for (var k = 1; k < parts.length; k++){
  var end = parts[k].indexOf("]");
  if (end > -1){
    var token = parts[k].slice(0, end).trim();
    if (token.toLowerCase().indexOf("doc_id:") === 0){ token = token.slice(token.indexOf(":")+1).trim(); }
    if (/^[a-z0-9-]+$/.test(token) && valid[token] && !seen[token]){ seen[token] = true; citations.push(token); }
  }
}
citations.sort();
var usage = resp.usage || {};
return [{ json: { answer: answer, citations: citations, retrieved: prep.retrieved, usage: { input_tokens: usage.input_tokens || 0, output_tokens: usage.output_tokens || 0, model: prep.anthropic.model } } }];` }, position: [1120, 300] }
});

const qRespond = node({
  type: 'n8n-nodes-base.respondToWebhook',
  version: 1.5,
  config: { name: 'Respond', parameters: { respondWith: 'firstIncomingItem' }, position: [1340, 300] }
});

export default workflow('rag-query', 'RAG Query (pgvector + Claude)')
  .add(qHook)
  .to(pgLoad)
  .to(buildReq)
  .to(callClaude)
  .to(parse)
  .to(qRespond);
