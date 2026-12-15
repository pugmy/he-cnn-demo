// 28x28 입력 칸. 마우스/터치로 그리고, getPixels()로 0~1 값 784개를 돌려준다.
const SIZE = 28

// 붓 모양: 가운데는 진하게, 주변은 옅게 (MNIST 글씨처럼 부드러운 가장자리)
const BRUSH = [
  [0, 0, 1.0],
  [1, 0, 0.55], [-1, 0, 0.55], [0, 1, 0.55], [0, -1, 0.55],
  [1, 1, 0.25], [-1, 1, 0.25], [1, -1, 0.25], [-1, -1, 0.25]
]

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
    getPixels: () => Array.from(pixels), // 784개, 0~1
    isEmpty: () => pixels.every((v) => v === 0),
    clear() { pixels.fill(0); render(); onChange?.() },
    setMode(m) { mode = m },
    setLocked(on) { canvas.dataset.locked = on ? 'true' : 'false' }
  }
}
