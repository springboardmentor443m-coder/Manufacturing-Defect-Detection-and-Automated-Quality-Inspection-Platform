export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  // Preflight stays off so the existing hand-written industrial design system
  // and legacy pages keep their exact base styles. The new analytics screen
  // uses Tailwind utilities tuned to the same Carbon & Cobalt palette.
  corePlugins: { preflight: false },
  theme: {
    extend: {
      colors: {
        ink: '#121624',
        'ink-2': '#343b4d',
        muted: '#687084',
        paper: '#f4f4f1',
        line: '#e4e5e0',
        cobalt: '#2f4bff',
        'cobalt-dark': '#1e34c4',
        'cobalt-soft': '#eef1ff',
        orange: '#ff6b2c',
        'orange-soft': '#fff1e8',
        good: '#0d9468',
        'good-soft': '#e5f6ef',
        amber: '#b56b0c',
        'amber-soft': '#fff3dc',
        danger: '#d24141',
        'danger-soft': '#fdeceb',
      },
      fontFamily: {
        sans: ['IBM Plex Sans', 'system-ui', 'sans-serif'],
        display: ['Sora', 'IBM Plex Sans', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
};
