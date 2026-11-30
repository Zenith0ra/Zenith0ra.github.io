const fs = require('fs');
const path = require('path');

const sourceDir = 'D:/Dev/Journal/New folder';
const outputDir = 'D:/Dev/Zenith0ra.github.io/assets/data/journal';

function readData(filename) {
  const html = fs.readFileSync(path.join(sourceDir, filename), 'utf8');
  const match = html.match(/const DATA = (\[.*?\]);/s);
  if (!match) throw new Error(`No DATA array in ${filename}`);
  return JSON.parse(match[1]);
}

const steamMeta = {
  '泰拉瑞亚': ['Re-Logic', '沙盒冒险'],
  '冰与火之舞': ['7th Beat Games', '音乐节奏'],
  '饥荒：联机版': ['Klei Entertainment', '生存冒险'],
  '极品飞车：热度 豪华版': ['Electronic Arts', '竞速'],
  '喵斯快跑': ['PeroPeroGames', '音乐节奏'],
  '战地风云5 决定版': ['Electronic Arts', '射击'],
  '星露谷物语': ['ConcernedApe', '模拟经营'],
  '死亡细胞': ['Motion Twin', '动作 Rogue'],
  '土豆兄弟': ['Blobfish', '动作 Rogue'],
  '文明VI': ['Firaxis Games', '策略'],
  '饿殍：明末千里行': ['零创游戏', '文字冒险'],
  '巫师3：狂猎（次世代版）': ['CD PROJEKT RED', '角色扮演'],
  '黑神话：悟空 豪华版': ['游戏科学', '动作角色扮演'],
  '求生之路2': ['Valve', '射击'],
  '逃离鸭科夫': ['Team Soda', '射击'],
  '壁纸引擎': ['Wallpaper Engine Team', '创意工具'],
  '底特律：化身为人': ['Quantic Dream', '互动叙事'],
  '二战前线合集 标准版': ['未标注厂商', '射击'],
  '影之刃零 豪华版（Steam平台）': ['S-GAME 灵游坊', '动作角色扮演'],
  '女神异闻录3 Reload / 女神异闻录5 皇家版': ['Atlus', '角色扮演']
};

const genreMeta = {
  '王者荣耀': 'MOBA', '无畏契约': '战术射击', '三角洲行动': '战术射击', '英雄联盟': 'MOBA',
  '明日方舟': '策略塔防', '明日方舟：终末地': '即时策略 RPG'
};

function eagleKind(product) {
  if (product.includes('协议通行证')) return '通行证';
  if (product === '月卡') return '月卡';
  if (/组合包|补给包|手提箱|零钱包|寻访包/.test(product)) return '礼包';
  return '游戏内购';
}

function tencentKind(product) {
  if (/通行证|手册/.test(product)) return '通行证';
  if (/点券|一元|解锁/.test(product)) return '点券充值';
  return '游戏内购';
}

const games = [];
readData('鹰角消费账单.html').forEach((x, i) => games.push({
  id: `hypergryph-${i + 1}`, t: x.t, company: '鹰角网络', game: x.g,
  genre: genreMeta[x.g], kind: eagleKind(x.p), product: x.p, amount: x.a,
  platform: '官方充值', source: x.src, pay: x.pay, confidence: '高'
}));

readData('腾讯充值账单.html').forEach((x, i) => games.push({
  id: `tencent-${i + 1}`, t: x.t, company: '腾讯游戏', game: x.g,
  genre: genreMeta[x.g] || '其他', kind: tencentKind(x.p), product: x.p, amount: x.a,
  platform: '官方充值', source: '腾讯充值', pay: x.pay, confidence: x.cf
}));

readData('Steam消费汇总.html').forEach((x, i) => {
  const baseGame = x.p.startsWith('死亡细胞 DLC') ? '死亡细胞' : x.p;
  const meta = steamMeta[baseGame] || ['未标注厂商', '其他'];
  games.push({
    id: `steam-${i + 1}`, t: x.t, company: meta[0], game: baseGame, genre: meta[1],
    kind: x.p.includes('DLC') ? 'DLC' : (baseGame === '壁纸引擎' ? '创意工具' : '游戏本体'),
    product: x.p, amount: x.a, platform: 'Steam',
    source: x.s === '商店' ? 'Steam 商店' : '第三方 CDKEY', pay: x.pay, confidence: '高'
  });
});

const extraPath = path.join(outputDir, 'game-supplement.json');
if (fs.existsSync(extraPath)) {
  games.push(...JSON.parse(fs.readFileSync(extraPath, 'utf8')));
}

games.sort((a, b) => a.t.localeCompare(b.t) || a.id.localeCompare(b.id));
fs.writeFileSync(path.join(outputDir, 'games.json'), JSON.stringify(games, null, 2) + '\n');
console.log(`Wrote ${games.length} game purchases; total CNY ${games.reduce((s, x) => s + x.amount, 0).toFixed(2)}`);
