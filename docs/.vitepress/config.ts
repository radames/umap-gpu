import { defineConfig } from 'vitepress';
import llmstxt from 'vitepress-plugin-llms';

export default defineConfig({
  // Served from https://radames.github.io/umap-gpu/ (see .github/workflows/pages.yml).
  base: '/umap-gpu/',
  title: 'umap-gpu',
  head: [['link', { rel: 'icon', href: 'data:,' }]],
  description:
    'UMAP for the browser: exact nearest neighbors and SGD on WebGPU, with a CPU fallback.',
  vite: {
    plugins: [llmstxt()],
  },
  themeConfig: {
    nav: [
      { text: 'Guide', link: '/guide/getting-started' },
      { text: 'API', link: '/guide/api' },
      // A static page next to the docs, not a VitePress route: `_self` makes the
      // link a full page load (the base is prepended).
      { text: 'Demo', link: '/demo/', target: '_self', noIcon: true },
    ],
    sidebar: [
      {
        text: 'Guide',
        items: [
          { text: 'Getting Started', link: '/guide/getting-started' },
          { text: 'Configuration', link: '/guide/configuration' },
          { text: 'API Reference', link: '/guide/api' },
          { text: 'Browser Support', link: '/guide/browser-support' },
        ],
      },
    ],
    socialLinks: [{ icon: 'github', link: 'https://github.com/radames/umap-gpu' }],
  },
});
