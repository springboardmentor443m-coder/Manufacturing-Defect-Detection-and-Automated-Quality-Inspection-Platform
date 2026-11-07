import { useEffect, useRef, useState } from 'react'

const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** One global listener feeds cursor coordinates to the nearest `.spotlight` element (no per-card handlers). */
export function installSpotlight() {
  if (window.__viSpotlight) return
  window.__viSpotlight = true
  let raf = 0
  let last = null
  document.addEventListener('pointermove', (e) => {
    last = e
    if (raf) return
    raf = requestAnimationFrame(() => {
      raf = 0
      const el = last.target instanceof Element ? last.target.closest('.spotlight') : null
      if (!el) return
      const r = el.getBoundingClientRect()
      el.style.setProperty('--mx', `${last.clientX - r.left}px`)
      el.style.setProperty('--my', `${last.clientY - r.top}px`)
    })
  }, { passive: true })
}

/** Adds `.in` to elements with `.reveal` inside the returned ref once they scroll into view. */
export function useReveal(deps = []) {
  const ref = useRef(null)
  useEffect(() => {
    const root = ref.current
    if (!root) return
    const els = root.querySelectorAll('.reveal')
    if (reduceMotion() || !('IntersectionObserver' in window)) { els.forEach((e) => e.classList.add('in')); return }
    const io = new IntersectionObserver((entries) => entries.forEach((en) => {
      if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target) }
    }), { threshold: 0.15, rootMargin: '0px 0px -40px 0px' })
    els.forEach((e) => io.observe(e))
    return () => io.disconnect()
  }, deps) // eslint-disable-line react-hooks/exhaustive-deps
  return ref
}

/** Counts up to `target` the first time the element becomes visible. */
export function useCountOnView(target, ms = 1400) {
  const ref = useRef(null)
  const [value, setValue] = useState(0)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    if (reduceMotion()) { setValue(target); return }
    let raf
    const run = () => {
      const t0 = performance.now()
      const tick = (t) => {
        const p = Math.min(1, (t - t0) / ms)
        setValue(target * (1 - Math.pow(1 - p, 4)))
        if (p < 1) raf = requestAnimationFrame(tick)
      }
      raf = requestAnimationFrame(tick)
    }
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); run() } }, { threshold: 0.4 })
    io.observe(el)
    return () => { io.disconnect(); cancelAnimationFrame(raf) }
  }, [target, ms])
  return [ref, value]
}

/** Subtle 3D tilt toward the cursor. Returns props to spread on the element. */
export function useTilt(max = 6) {
  const ref = useRef(null)
  const onPointerMove = (e) => {
    const el = ref.current
    if (!el || reduceMotion()) return
    const r = el.getBoundingClientRect()
    const x = (e.clientX - r.left) / r.width - 0.5
    const y = (e.clientY - r.top) / r.height - 0.5
    el.style.transform = `perspective(1000px) rotateX(${(-y * max).toFixed(2)}deg) rotateY(${(x * max).toFixed(2)}deg)`
  }
  const onPointerLeave = () => { if (ref.current) ref.current.style.transform = '' }
  return { ref, onPointerMove, onPointerLeave, style: { transition: 'transform .25s ease-out', transformStyle: 'preserve-3d' } }
}

/** Celebration burst (DOM + Web Animations, no canvas or library). */
export function confetti({ x = window.innerWidth / 2, y = window.innerHeight / 3, count = 70 } = {}) {
  if (reduceMotion()) return
  const colors = ['#22D3EE', '#34D399', '#FBBF24', '#F472B6', '#818CF8', '#FB923C']
  const layer = document.createElement('div')
  layer.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:200;overflow:hidden'
  document.body.appendChild(layer)
  for (let i = 0; i < count; i++) {
    const p = document.createElement('i')
    const size = 6 + Math.random() * 6
    p.style.cssText = `position:absolute;left:${x}px;top:${y}px;width:${size}px;height:${size * 0.45}px;background:${colors[i % colors.length]};border-radius:2px`
    layer.appendChild(p)
    const angle = Math.random() * Math.PI * 2
    const speed = 160 + Math.random() * 320
    const dx = Math.cos(angle) * speed
    const dy = Math.sin(angle) * speed - 220
    p.animate([
      { transform: 'translate(0,0) rotate(0deg)', opacity: 1 },
      { transform: `translate(${dx}px, ${dy + 520}px) rotate(${Math.random() * 900 - 450}deg)`, opacity: 0 },
    ], { duration: 1400 + Math.random() * 900, easing: 'cubic-bezier(.2,.6,.4,1)', fill: 'forwards' })
  }
  setTimeout(() => layer.remove(), 2600)
}
