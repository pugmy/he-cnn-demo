// 이 서버는 비밀키를 다루지 않아요. 복호화·키 생성 객체를 만들지 마세요(docs/API.md 보안 원칙).
import express from 'express'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import pkg from './package.json' with { type: 'json' }
import { params, modelKind } from './params.js'
import { modelLoaded, loadKeys, loadCiphertext, infer, zstd } from './infer.js'

const TTL_MS = 30 * 60 * 1000
const MAX_SESSIONS = 5 // 키가 세션당 약 30MB라서 가득 차면 가장 오래된 세션을 지워요
const sessions = new Map() // id -> { relin, galois, last }

const dropSession = (id) => {
  const s = sessions.get(id)
  if (!s) return
  s.relin.delete(); s.galois.delete(); sessions.delete(id)
}
setInterval(() => { for (const [id, s] of sessions) if (Date.now() - s.last > TTL_MS) dropSession(id) }, 60_000).unref()

class ApiError extends Error {
  constructor(status, code, message) { super(message); this.status = status; this.code = code }
}
const isB64 = (v) => typeof v === 'string' && v.length > 0

const app = express()
app.use(express.json({ limit: '64mb' })) // 기본 100KB로는 Galois키(약 33MB)가 413이 나요
app.use('/vendor/node-seal', express.static(fileURLToPath(new URL('./node_modules/node-seal/dist', import.meta.url)))) // 브라우저용 node-seal(서버와 같은 버전)
// 모델 가중치는 공개해도 되는 값이라 브라우저의 평문 비교용으로 그대로 내보내요.
app.get('/model/weights.json', (req, res) => res.sendFile(fileURLToPath(new URL(modelKind === 'mlp' ? '../model/weights.json' : '../model/weights_cnn.json', import.meta.url))))
app.use(express.static(fileURLToPath(new URL('../client', import.meta.url))))

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', modelLoaded: modelLoaded(), nodeSealVersion: pkg.dependencies['node-seal'] })
})

app.get('/api/params', (req, res) => {
  res.json(params)
})

app.post('/api/session', (req, res) => {
  const { relinKeys, galoisKeys } = req.body ?? {}
  if (!isB64(relinKeys) || !isB64(galoisKeys)) throw new ApiError(400, 'BAD_REQUEST', 'relinKeys와 galoisKeys(base64 문자열)가 필요해요.')
  const t0 = performance.now()
  let keys
  try { keys = loadKeys(relinKeys, galoisKeys) } catch (e) {
    console.error('키 로드 실패:', e)
    throw new ApiError(400, 'INVALID_KEYS', '키를 읽지 못했어요. /api/params를 다시 받아 같은 설정으로 키를 만들어 주세요.')
  }
  if (sessions.size >= MAX_SESSIONS) dropSession(sessions.keys().next().value)
  const sessionId = randomUUID()
  sessions.set(sessionId, { ...keys, last: Date.now() })
  const loadKeysMs = Math.round(performance.now() - t0)
  console.log(`session ${sessionId} keys ${relinKeys.length + galoisKeys.length}B ${loadKeysMs}ms`)
  res.status(201).json({ sessionId, expiresInSec: TTL_MS / 1000, timingMs: { loadKeys: loadKeysMs } })
})

app.post('/api/infer', (req, res) => {
  const { sessionId, ciphertext } = req.body ?? {}
  if (typeof sessionId !== 'string' || !isB64(ciphertext)) throw new ApiError(400, 'BAD_REQUEST', 'sessionId와 ciphertext(base64 문자열)가 필요해요.')
  if (!modelLoaded()) throw new ApiError(503, 'MODEL_NOT_READY', '모델을 아직 못 읽었어요. 잠시 후 다시 시도해 주세요.')
  const s = sessions.get(sessionId)
  if (!s) throw new ApiError(404, 'SESSION_NOT_FOUND', '세션이 없거나 만료됐어요. 키를 다시 올려 주세요.')
  s.last = Date.now()
  const t0 = performance.now()
  let x
  try { x = loadCiphertext(ciphertext); if (x.size() !== 2) throw new Error('size ' + x.size()) } catch (e) {
    console.error('암호문 로드 실패:', e)
    throw new ApiError(400, 'INVALID_CIPHERTEXT', '암호문을 읽지 못했어요. 다시 암호화해서 시도해 주세요.')
  }
  const t1 = performance.now()
  let out
  try {
    out = infer(x, s)
    const result = out.saveToBase64(zstd)
    const t2 = performance.now()
    console.log(`infer in ${ciphertext.length}B out ${result.length}B ${Math.round(t2 - t0)}ms`)
    res.json({
      ciphertext: result, outputLength: params.output.length,
      timingMs: { load: Math.round(t1 - t0), compute: Math.round(t2 - t1), total: Math.round(t2 - t0) },
      bytes: { request: ciphertext.length, response: result.length }
    })
  } finally { x.delete(); out?.delete() }
})

app.delete('/api/session/:sessionId', (req, res) => {
  dropSession(req.params.sessionId)
  res.status(204).end()
})

// 에러는 항상 { error: { code, message } } 모양 (docs/API.md 에러 형식)
app.use((err, req, res, next) => {
  if (res.headersSent) return next(err)
  if (err.type === 'entity.too.large') err = new ApiError(413, 'PAYLOAD_TOO_LARGE', '본문이 64MB를 넘어요.')
  else if (err.type === 'entity.parse.failed') err = new ApiError(400, 'BAD_REQUEST', 'JSON을 읽지 못했어요.')
  else if (!(err instanceof ApiError)) { console.error(err); err = new ApiError(500, 'INTERNAL', '서버 오류가 났어요.') }
  res.status(err.status).json({ error: { code: err.code, message: err.message } })
})

// 데모는 노트북 한 대에서만 쓰므로 외부 기기 접속은 받지 않아요.
export const server = app.listen(Number(process.env.PORT ?? 3000), 'localhost', () => {
  console.log(`http://localhost:${server.address().port}`)
})
