// client/js/api.js
const USE_MOCK = false // docs/API.md의 mock 스위치. 서버와 연결됨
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
  // 413이나 프록시의 HTML 에러 페이지처럼 JSON이 아닌 응답도 올 수 있어서 먼저 글자로 읽는다
  const text = await res.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = null }
  if (!res.ok) {
    const err = data && data.error
    const message = (err && err.message) || statusMessage(res.status)
    const code = (err && err.code) || statusCode(res.status)
    throw Object.assign(new Error(message), { code, status: res.status })
  }
  if (data === null) throw Object.assign(new Error('서버 응답을 읽을 수 없어요.'), { code: 'BAD_RESPONSE', status: res.status })
  return data
}

// 서버가 { error: { code, message } }를 주지 못했을 때 상태 코드로 대신 만드는 메시지
function statusMessage(status) {
  if (status === 413) return '보내는 데이터가 너무 커요. 서버의 요청 크기 제한을 확인해 주세요. (413)'
  if (status === 404) return '요청한 주소를 찾을 수 없어요. (404)'
  if (status === 503) return '서버가 아직 준비되지 않았어요. 잠시 후 다시 시도해 주세요. (503)'
  if (status >= 500) return `서버 오류가 났어요. (${status})`
  return `요청이 실패했어요. (${status})`
}

function statusCode(status) {
  if (status === 413) return 'PAYLOAD_TOO_LARGE'
  if (status === 503) return 'MODEL_NOT_READY'
  if (status >= 500) return 'INTERNAL'
  return 'HTTP_' + status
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
