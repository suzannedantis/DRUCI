/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
    "./public/index.html"
  ],
  theme: {
    extend: {
      fontFamily: {
        serif: ['Fraunces', 'Georgia', 'serif'],
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
      colors: {
        abyss: '#04141F',
        tealreef: '#0E7C86',
        surfacecyan: '#38BDF8',
        coralaccent: '#F97316',
        healthy: '#10B981',
        bleached: '#F5EFE6',
        dead: '#8D7B68',
      },
    },
  },
  plugins: [],
};
