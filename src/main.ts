import './style.css';

import { GifCompressorApp } from './ui/app';

const root = document.querySelector<HTMLElement>('#app');
if (!root) {
  throw new Error('Missing #app mount root');
}

new GifCompressorApp(root);
