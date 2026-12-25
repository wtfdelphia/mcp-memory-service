import { test } from 'node:test'
import assert from 'node:assert/strict'
import http from 'node:http'

import { _internal } from '../memory-plugin.js'

const { normalizeStores, searchMemories, storeMemoryHttp } = _internal

function configFor(endpoint, memoryService = {}) {
  return {
    memoryService: {
      endpoint,
      apiKey: 'test-key',
      timeoutMs: 2000,
      allowSelfSignedCerts: false,
      ...normalizeStores(memoryService),
    },
  }
}

async function withServer(handler, run) {
  const requests = []
  const server = http.createServer(async (req, res) => {
    let body = ''
    for await (const chunk of req) body += chunk
    requests.push({ url: req.url, body: JSON.parse(body || '{}') })
    res.setHeader('Content-Type', 'application/json')
    handler(req, res)
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    return await run(`http://127.0.0.1:${server.address().port}`, requests)
  } finally {
    await new Promise((resolve) => server.close(resolve))
  }
}

test('store config defaults keep default-store behavior', () => {
  assert.deepEqual(normalizeStores({}), { writeStore: 'default', readStores: ['default'] })
  assert.deepEqual(normalizeStores({ writeStore: 'opencode' }),
    { writeStore: 'opencode', readStores: ['default', 'opencode'] })
  assert.deepEqual(normalizeStores({ writeStore: '', readStores: 'opencode' }),
    { writeStore: 'default', readStores: ['default'] })
})

test('capture writes to writeStore and search reads every readStore', async () => {
  await withServer((req, res) => {
    if (req.url === '/api/search') {
      res.end(JSON.stringify({ results: [
        { memory: { content: 'shared fact', content_hash: 'h1', tags: [] } },
      ] }))
    } else {
      res.end(JSON.stringify({ success: true, content_hash: 'h2' }))
    }
  }, async (endpoint, requests) => {
    const config = configFor(endpoint, { writeStore: 'opencode' })
    await storeMemoryHttp(config, 'hello', ['auto-capture'], 'note')
    const memories = await searchMemories(config, 'fact', [], 5)
    const writes = requests.filter((r) => r.url === '/api/memories')
    assert.equal(writes[0].body.store, 'opencode')
    const searches = requests.filter((r) => r.url === '/api/search')
    assert.deepEqual(searches.map((r) => r.body.store), ['default', 'opencode'])
    assert.equal(memories.length, 1)
  })
})
