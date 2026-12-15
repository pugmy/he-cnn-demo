// public/js/api.js
const USE_MOCK = true // 서버가 준비되면 false로 바꾸기
const wait = (ms) => new Promise((r) => setTimeout(r, ms))

const MOCK_PARAMS = {
  scheme: 'ckks', polyModulusDegree: 8192, coeffModulusBits: [50, 35, 35, 35, 60],
  scaleBits: 35, securityLevel: 128, compression: 'zstd', slotCount: 4096,
  galoisSteps: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,48,64,80,96,112,128,256,512],
  input: { length: 784, paddedLength: 1024, replicas: 4, pixelRange: [0, 1] },
  output: { length: 10, labels: ['0','1','2','3','4','5','6','7','8','9'] },
  model: { name: 'fc-784-128-sq-10', layers: ['fc 784→128', 'x^2', 'fc 128→10'], plaintextAccuracy: 0.97 }
}

async function call(method, path, body) {
  const res = await fetch(path, {
    method, headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined
  })
  if (res.status === 204) return null
  const data = await res.json()
  if (!res.ok) throw Object.assign(new Error(data.error.message), { code: data.error.code })
  return data
}

export async function getParams() {
  if (USE_MOCK) { await wait(100); return MOCK_PARAMS }
  return call('GET', '/api/params')
}

export async function openSession(relinKeys, galoisKeys) {
  if (USE_MOCK) { await wait(1500); return { sessionId: 'mock-session', expiresInSec: 1800, timingMs: { loadKeys: 190 } } }
  return call('POST', '/api/session', { relinKeys, galoisKeys })
}

export async function infer(sessionId, ciphertext) {
  if (USE_MOCK) {
    await wait(500)
    return { ciphertext: 'MOCK:' + ciphertext.slice(0, 40), outputLength: 10,
      timingMs: { load: 8, compute: 480, total: 495 }, bytes: { request: 255000, response: 153000 } }
  }
  return call('POST', '/api/infer', { sessionId, ciphertext })
}
