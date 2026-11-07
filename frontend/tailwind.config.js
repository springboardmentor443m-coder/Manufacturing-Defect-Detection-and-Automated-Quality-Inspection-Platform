/** @type {import('tailwindcss').Config} */

// Every colour reads a CSS variable so the whole UI can switch between dark and light themes
// (variables live in src/palette.generated.css and src/index.css). `<alpha-value>` keeps
// opacity modifiers like bg-signal/10 working.
const v = (name) => `rgb(var(--${name}) / <alpha-value>)`
const SHADES = ['50', '100', '200', '300', '400', '500', '600', '700', '800', '900', '950']
const palette = (p) => Object.fromEntries(SHADES.map((s) => [s, v(`${p}-${s}`)]))

export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      colors: {
        ink: Object.fromEntries(['950', '900', '850', '800', '700', '600', '500'].map((s) => [s, v(`ink-${s}`)])),
        signal: { DEFAULT: v('signal'), soft: v('signal-soft'), dim: v('signal-dim') },
        pass: v('pass'),
        warn: v('warn'),
        fail: v('fail'),
        ...Object.fromEntries(['slate', 'sky', 'fuchsia', 'emerald', 'amber', 'orange', 'rose', 'indigo', 'cyan'].map((p) => [p, palette(p)])),
      },
      boxShadow: {
        glow: '0 0 0 1px rgb(var(--signal) / .25), 0 8px 30px -8px rgb(var(--signal) / .35)',
        panel: 'var(--shadow-panel)',
        lift: 'var(--shadow-lift)',
      },
      keyframes: {
        scan: { '0%': { transform: 'translateY(-10%)' }, '100%': { transform: 'translateY(110%)' } },
        fadeUp: { '0%': { opacity: 0, transform: 'translateY(8px)' }, '100%': { opacity: 1, transform: 'none' } },
        pageIn: { '0%': { opacity: 0, transform: 'translateY(10px)', filter: 'blur(4px)' }, '100%': { opacity: 1, transform: 'none', filter: 'none' } },
        shimmer: { '100%': { transform: 'translateX(100%)' } },
        pulseRing: { '0%': { transform: 'scale(.9)', opacity: 0.8 }, '100%': { transform: 'scale(1.6)', opacity: 0 } },
        toastIn: { '0%': { opacity: 0, transform: 'translateY(12px) scale(.98)' }, '100%': { opacity: 1, transform: 'none' } },
        float: { '0%,100%': { transform: 'translate3d(0,0,0)' }, '50%': { transform: 'translate3d(0,-14px,0)' } },
        drift: { '0%': { transform: 'translate(0,0) scale(1)' }, '33%': { transform: 'translate(40px,-30px) scale(1.08)' }, '66%': { transform: 'translate(-30px,20px) scale(.95)' }, '100%': { transform: 'translate(0,0) scale(1)' } },
        gradientShift: { '0%,100%': { backgroundPosition: '0% 50%' }, '50%': { backgroundPosition: '100% 50%' } },
        marquee: { '0%': { transform: 'translateX(0)' }, '100%': { transform: 'translateX(-50%)' } },
        progress: { '0%': { transform: 'scaleX(0)' }, '60%': { transform: 'scaleX(.75)' }, '100%': { transform: 'scaleX(.92)' } },
        spinIn: { '0%': { transform: 'rotate(-90deg) scale(.4)', opacity: 0 }, '100%': { transform: 'none', opacity: 1 } },
        popIn: { '0%': { transform: 'scale(.92)', opacity: 0 }, '100%': { transform: 'none', opacity: 1 } },
      },
      // Entrance animations use fill-mode `backwards`, not `both`: a filled transform/filter would make the
      // element the containing block for position:fixed children (modals, image viewer) after it finishes.
      animation: {
        scan: 'scan 3.2s cubic-bezier(.45,0,.55,1) infinite alternate',
        fadeUp: 'fadeUp .45s ease-out backwards',
        pageIn: 'pageIn .4s cubic-bezier(.2,.7,.2,1) backwards',
        shimmer: 'shimmer 1.4s infinite',
        pulseRing: 'pulseRing 1.6s ease-out infinite',
        toastIn: 'toastIn .25s ease-out backwards',
        float: 'float 6s ease-in-out infinite',
        drift: 'drift 18s ease-in-out infinite',
        gradient: 'gradientShift 6s ease infinite',
        marquee: 'marquee 40s linear infinite',
        progress: 'progress 2.5s cubic-bezier(.1,.6,.2,1) forwards',
        spinIn: 'spinIn .35s cubic-bezier(.2,.8,.2,1.2) backwards',
        popIn: 'popIn .25s cubic-bezier(.2,.8,.2,1.1) backwards',
      },
    },
  },
  plugins: [],
}
