// 28x28 입력 칸. 마우스/터치로 그리고, getPixels()로 0~1 값 784개를 돌려준다.
const SIZE = 28

// 붓 모양: 가운데는 진하게, 주변은 옅게 (MNIST 글씨처럼 부드러운 가장자리)
const BRUSH = [
  [0, 0, 1.0],
  [1, 0, 0.55], [-1, 0, 0.55], [0, 1, 0.55], [0, -1, 0.55],
  [1, 1, 0.25], [-1, 1, 0.25], [1, -1, 0.25], [-1, -1, 0.25]
]

// MNIST 전처리와 같은 방식으로 맞춘다.
// 1) 그린 부분만 잘라서 긴 변이 20칸이 되게 비율 유지하며 줄이거나 늘리고
// 2) 28x28 안에서 무게중심이 (14, 14)에 오도록 옮긴다.
const FIT = 20
const INK = 0.05 // 이보다 옅은 칸은 빈칸으로 보고 범위 계산에서 뺀다

export function normalizeLikeMnist(src) {
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (src[y * SIZE + x] > INK) {
        if (x < x0) x0 = x
        if (x > x1) x1 = x
        if (y < y0) y0 = y
        if (y > y1) y1 = y
      }
    }
  }
  const out = new Float32Array(SIZE * SIZE)
  if (x1 < 0) return out // 빈 그림

  // 1) 잘라낸 w×h를 긴 변 20칸에 맞춘 tw×th로 면적 평균 리샘플
  const w = x1 - x0 + 1, h = y1 - y0 + 1
  const s = FIT / Math.max(w, h)
  const tw = Math.max(1, Math.round(w * s)), th = Math.max(1, Math.round(h * s))
  const sx = w / tw, sy = h / th
  const box = new Float32Array(tw * th)
  for (let ty = 0; ty < th; ty++) {
    for (let tx = 0; tx < tw; tx++) {
      const ax = tx * sx, bx = ax + sx, ay = ty * sy, by = ay + sy
      let sum = 0, area = 0
      for (let yy = Math.floor(ay); yy < Math.min(h, Math.ceil(by)); yy++) {
        const wy = Math.min(by, yy + 1) - Math.max(ay, yy)
        for (let xx = Math.floor(ax); xx < Math.min(w, Math.ceil(bx)); xx++) {
          const wx = Math.min(bx, xx + 1) - Math.max(ax, xx)
          sum += src[(y0 + yy) * SIZE + (x0 + xx)] * wx * wy
          area += wx * wy
        }
      }
      box[ty * tw + tx] = Math.min(1, sum / area)
    }
  }

  // 2) 무게중심이 가운데(14, 14)에 오도록 놓을 위치 계산. 그림이 칸 밖으로 나가지 않게 제한
  let m = 0, mx = 0, my = 0
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) {
      const v = box[y * tw + x]
      m += v; mx += v * (x + 0.5); my += v * (y + 0.5)
    }
  }
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
  const ox = clamp(Math.round(SIZE / 2 - mx / m), 0, SIZE - tw)
  const oy = clamp(Math.round(SIZE / 2 - my / m), 0, SIZE - th)
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) out[(oy + y) * SIZE + (ox + x)] = box[y * tw + x]
  }
  return out
}

export function createGrid(canvas, { onChange } = {}) {
  const ctx = canvas.getContext('2d')
  const pixels = new Float32Array(SIZE * SIZE)
  let mode = 'draw' // 'draw' | 'erase'
  let drawing = false
  let last = null

  function render() {
    const w = canvas.width
    const cell = w / SIZE
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, w, w)
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const v = pixels[y * SIZE + x]
        if (v > 0) {
          const g = Math.round(255 * (1 - v))
          ctx.fillStyle = `rgb(${g},${g},${g})`
          ctx.fillRect(x * cell, y * cell, cell, cell)
        }
      }
    }
    // 칸 선
    ctx.strokeStyle = 'rgba(120,130,150,0.18)'
    ctx.lineWidth = 1
    ctx.beginPath()
    for (let i = 0; i <= SIZE; i++) {
      const p = Math.round(i * cell) + 0.5
      ctx.moveTo(p, 0); ctx.lineTo(p, w)
      ctx.moveTo(0, p); ctx.lineTo(w, p)
    }
    ctx.stroke()
  }

  function stamp(cx, cy) {
    for (const [dx, dy, s] of BRUSH) {
      const x = cx + dx, y = cy + dy
      if (x < 0 || y < 0 || x >= SIZE || y >= SIZE) continue
      const i = y * SIZE + x
      pixels[i] = mode === 'draw' ? Math.max(pixels[i], s) : (s >= 0.5 ? 0 : pixels[i])
    }
  }

  function cellAt(ev) {
    const r = canvas.getBoundingClientRect()
    const x = Math.floor(((ev.clientX - r.left) / r.width) * SIZE)
    const y = Math.floor(((ev.clientY - r.top) / r.height) * SIZE)
    return [Math.min(SIZE - 1, Math.max(0, x)), Math.min(SIZE - 1, Math.max(0, y))]
  }

  // 두 점 사이를 칸 단위로 채워서 빠르게 그어도 선이 끊기지 않게
  function line(a, b) {
    const steps = Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1]), 1)
    for (let t = 0; t <= steps; t++) {
      stamp(Math.round(a[0] + ((b[0] - a[0]) * t) / steps), Math.round(a[1] + ((b[1] - a[1]) * t) / steps))
    }
  }

  canvas.addEventListener('pointerdown', (ev) => {
    if (canvas.dataset.locked === 'true') return
    drawing = true
    canvas.setPointerCapture(ev.pointerId)
    last = cellAt(ev)
    line(last, last)
    render()
    onChange?.()
  })
  canvas.addEventListener('pointermove', (ev) => {
    if (!drawing) return
    const cur = cellAt(ev)
    line(last, cur)
    last = cur
    render()
    onChange?.()
  })
  const stop = () => { drawing = false; last = null }
  canvas.addEventListener('pointerup', stop)
  canvas.addEventListener('pointercancel', stop)

  render()

  return {
    getPixels: () => Array.from(normalizeLikeMnist(pixels)), // 784개, 0~1, MNIST처럼 크기·위치 맞춤
    getRawPixels: () => Array.from(pixels), // 그린 그대로
    isEmpty: () => pixels.every((v) => v === 0),
    clear() { pixels.fill(0); render(); onChange?.() },
    setMode(m) { mode = m },
    setLocked(on) { canvas.dataset.locked = on ? 'true' : 'false' }
  }
}
