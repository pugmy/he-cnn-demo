// 평문 기준 계산(float64): 가중치 파일 모양으로 mlp와 cnn을 가려요. 테스트·측정 코드가 암호문 결과와 비교할 때 써요.
export function plainLogits(W, x) {
  let feats
  if (W.type === 'cnn') {
    const { k, stride: s, channels: C, outSize: O, W: cw, b } = W.conv
    feats = []
    for (let c = 0; c < C; c++) for (let y = 0; y < O; y++) for (let xx = 0; xx < O; xx++) {
      let z = b[c]
      for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) z += cw[c][ky][kx] * x[(s * y + ky) * 28 + s * xx + kx]
      feats.push(z * z)
    }
  } else {
    feats = W.W1.map((row, i) => { let z = W.b1[i]; for (let j = 0; j < row.length; j++) z += row[j] * x[j]; return z * z })
  }
  return W.W2.map((row, i) => { let z = W.b2[i]; for (let j = 0; j < row.length; j++) z += row[j] * feats[j]; return z })
}
