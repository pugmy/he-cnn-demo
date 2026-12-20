// GET /api/params 응답. docs/API.md와 같은 값이어야 해요.
export const params = {
  scheme: 'ckks',
  polyModulusDegree: 8192,
  coeffModulusBits: [50, 35, 35, 35, 60],
  scaleBits: 35,
  securityLevel: 128,
  compression: 'zstd',
  slotCount: 4096,
  galoisSteps: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 48, 64, 80, 96, 112, 128, 256, 512],
  input: { length: 784, paddedLength: 1024, replicas: 4, pixelRange: [0, 1] },
  output: { length: 10, labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] },
  model: { name: 'fc-784-128-sq-10', layers: ['fc 784→128', 'x^2', 'fc 128→10'], plaintextAccuracy: 0.9742 }
}
