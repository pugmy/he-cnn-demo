// GET /api/params 응답. docs/API.md와 같은 값이어야 해요.
// 모델은 환경변수 MODEL로 고르고(기본 cnn, MODEL=mlp면 예전 784-128-x²-10), 둘 다 같은 암호 파라미터(N=8192, 깊이 3)를 써요.
import fs from 'node:fs'

const readJson = (rel) => { try { return JSON.parse(fs.readFileSync(new URL(rel, import.meta.url))) } catch { return null } }
export const modelKind = process.env.MODEL === 'mlp' ? 'mlp' : 'cnn'

const base = {
  scheme: 'ckks',
  polyModulusDegree: 8192,
  coeffModulusBits: [50, 35, 35, 35, 60],
  scaleBits: 35,
  securityLevel: 128,
  compression: 'zstd',
  slotCount: 4096,
  input: { length: 784, paddedLength: 1024, replicas: 4, pixelRange: [0, 1] },
  output: { length: 10, labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] }
}

// CNN이 쓰는 회전 칸수: 합성곱 baby(1..k-1)·giant(28·ky) + 완전연결 baby(1..3)·giant(4,8,12)·합치기(16..2048)
export const cnnGaloisSteps = (k) => [...new Set([
  ...Array.from({ length: k - 1 }, (_, i) => i + 1), ...Array.from({ length: k - 1 }, (_, i) => 28 * (i + 1)),
  1, 2, 3, 4, 8, 12, 16, 32, 64, 128, 256, 512, 1024, 2048
])].sort((a, b) => a - b)

function mlpParams() {
  return {
    ...base,
    galoisSteps: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 48, 64, 80, 96, 112, 128, 256, 512],
    model: { kind: 'mlp', name: 'fc-784-128-sq-10', layers: ['fc 784→128', 'x^2', 'fc 128→10'], plaintextAccuracy: 0.9742 }
  }
}

function cnnParams() {
  const W = readJson('../model/weights_cnn.json'), stats = readJson('../model/stats_cnn.json')
  const { k = 3, stride = 1, channels = 4, outSize = 26 } = W?.conv ?? {}
  return {
    ...base,
    galoisSteps: cnnGaloisSteps(k),
    model: {
      kind: 'cnn', name: `cnn-${k}x${k}-s${stride}-c${channels}-sq-10`,
      layers: [`conv ${k}×${k} ×${channels}채널 (stride ${stride})`, 'x^2', `fc ${channels * outSize * outSize}→10`],
      plaintextAccuracy: stats?.plaintextAccuracy ?? null
    }
  }
}

export const params = modelKind === 'mlp' ? mlpParams() : cnnParams()
