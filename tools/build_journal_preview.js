const fs = require('fs');
const path = require('path');
const root = 'D:/Dev/Zenith0ra.github.io';
const source = fs.readFileSync(path.join(root, '_tabs/journal.html'), 'utf8').replace(/^---[\s\S]*?---\s*/, '');
const html = source
  .replace("{{ '/assets/css/journal.css' | relative_url }}", '/assets/css/journal.css')
  .replace("{{ '/assets/js/journal.js' | relative_url }}", '/assets/js/journal.js')
  .replace("{{ '/' | relative_url }}", '/');
const output = path.join(root, '_site/journal');
fs.mkdirSync(output, { recursive: true });
fs.writeFileSync(path.join(output, 'index.html'), html);
for (const [sourcePath, targetPath] of [
  ['assets/css/journal.css', 'assets/css/journal.css'],
  ['assets/js/journal.js', 'assets/js/journal.js'],
  ['assets/data/journal', 'assets/data/journal']
]) {
  const target = path.join(root, '_site', targetPath);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.cpSync(path.join(root, sourcePath), target, { recursive: true });
}
console.log('Preview written to _site/journal/index.html with static assets');
