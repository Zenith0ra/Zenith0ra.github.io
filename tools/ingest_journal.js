#!/usr/bin/env node
/**
 * 把 Journal 目录里的日记 txt 增量并入网站数据。
 *
 * 用法：
 *   node tools/ingest_journal.js                 # 默认读取 D:/Dev/Journal/New folder
 *   node tools/ingest_journal.js <目录>          # 指定其他日记目录
 *   node tools/ingest_journal.js --dry           # 只预览解析结果，不写文件
 *
 * 规则：
 *   1. 只追加 days.json 中尚不存在的日期，绝不覆盖已经人工润色过的旧记录。
 *   2. 前一天日记首行的“昨日睡眠”写入 sleep.json，日期归属到那一夜。
 *   3. 新记录的标题自动取正文首句，可在 days.json 里改成更贴切的短标题。
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const DATA = path.join(ROOT, 'assets/data/journal');
const args = process.argv.slice(2);
const dry = args.includes('--dry');
const sourceDir = args.find(arg => !arg.startsWith('--')) || 'D:/Dev/Journal/New folder';

const TOPIC_RULES = [
  ['饮食', /吃|饭|餐|食堂|外卖|奶茶|咖啡|包子|面|汉堡|水果/],
  ['游戏', /游戏|方舟|终末地|英雄联盟|无畏契约|Steam|P3|抽卡|月卡|通关|副本|rank/i],
  ['学习', /课|作业|考试|复习|论文|报告|CAD|答辩|实验|pre|展示/i],
  ['运动', /跑步|健身|单杠|拉伸|配速|公里/],
  ['睡眠', /睡|起床|困|熬夜|午觉/],
  ['消费', /花了|买了|充了|付款|账单|预算|块|元/]
];

const pad = value => String(value).padStart(2, '0');
const iso = date => `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;

function parseFileDate(name) {
  const matched = name.match(/(\d{1,2})\s*月\s*(\d{1,2})\s*日/);
  if (!matched) return null;
  const month = Number(matched[1]);
  const day = Number(matched[2]);
  const today = new Date();
  let year = today.getFullYear();
  const candidate = new Date(year, month - 1, day);
  if (candidate - today > 1000 * 60 * 60 * 24 * 30) year -= 1;
  return iso(new Date(year, month - 1, day));
}

function parseSleep(text) {
  const matched = text.match(/昨日睡眠\s*(\d{1,2})\s*[：:点]\s*(\d{1,2})?\s*[分]?\s*(?:到|至|-|—|~)\s*(\d{1,2})\s*[：:点]\s*(\d{1,2})?/);
  if (!matched) return null;
  const start = Number(matched[1]) * 60 + Number(matched[2] || 0);
  let end = Number(matched[3]) * 60 + Number(matched[4] || 0);
  if (end <= start) end += 24 * 60;
  return {
    start: `${pad(Math.floor(start / 60) % 24)}:${pad(start % 60)}`,
    end: `${pad(Math.floor(end / 60) % 24)}:${pad(end % 60)}`,
    minutes: end - start
  };
}

function parseTime(paragraph) {
  const matched = paragraph.match(/^\s*(\d{1,2})\s*[：:点]\s*(\d{1,2})?/);
  if (!matched) return null;
  const hour = Number(matched[1]);
  if (hour > 24) return null;
  return `${pad(hour)}:${pad(Number(matched[2] || 0))}`;
}

function guessTopic(paragraph) {
  const hit = TOPIC_RULES.find(([, pattern]) => pattern.test(paragraph));
  return hit ? hit[0] : '日常';
}

function guessMeals(paragraphs) {
  const meals = [];
  const rules = [
    ['早餐', /早上|早餐|早饭|早晨/],
    ['午餐', /中午|午饭|午餐|午间|12\s*点|十二点/],
    ['晚餐', /晚上|晚饭|晚餐|夜宵|傍晚/]
  ];
  const foodPattern = /吃|饭|餐/;
  for (const [type, timePattern] of rules) {
    const paragraph = paragraphs.find(item => timePattern.test(item) && foodPattern.test(item));
    if (!paragraph) continue;
    const sentence = paragraph.split(/[。！？]/).find(item => foodPattern.test(item)) || paragraph;
    const text = sentence.replace(/^[^吃]*吃/, '吃').replace(/^[，,、]/, '');
    meals.push({ type, text: text.slice(0, 60) });
  }
  return meals;
}

function parseDiary(file, date) {
  const raw = fs.readFileSync(file, 'utf8').replace(/\r/g, '');
  const lines = raw.split('\n');
  const paragraphs = raw
    .split(/\n\s*\n/)
    .map(item => item.replace(/\s+/g, ' ').trim())
    .filter(Boolean);

  const sleepParagraph = lines.find(line => /昨日睡眠/.test(line)) || '';
  const sleep = parseSleep(sleepParagraph);
  const body = paragraphs.filter(item => !/^昨日睡眠/.test(item) && !/^\d{1,2}\s*月\s*\d{1,2}\s*日$/.test(item));
  const titleSource = body[0] || '';
  const title = titleSource.length <= 24 ? titleSource.replace(/[。！？]$/, '') : `${Number(date.slice(5, 7))} 月 ${Number(date.slice(8, 10))} 日`;

  return {
    date,
    title,
    tags: [...new Set(body.map(guessTopic))].filter(tag => tag !== '日常').slice(0, 3),
    meals: guessMeals(body),
    entries: body.map(paragraph => {
      const time = parseTime(paragraph);
      const entry = { topic: guessTopic(paragraph), text: paragraph };
      if (time) entry.time = time;
      return entry;
    }),
    sleep,
    source: path.basename(file)
  };
}

function loadJSON(name, fallback) {
  const file = path.join(DATA, name);
  if (!fs.existsSync(file)) return fallback;
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function saveJSON(name, value) {
  fs.writeFileSync(path.join(DATA, name), JSON.stringify(value, null, 2) + '\n');
}

function main() {
  if (!fs.existsSync(sourceDir)) {
    console.error(`找不到日记目录：${sourceDir}`);
    process.exit(1);
  }
  const files = fs.readdirSync(sourceDir).filter(name => name.endsWith('.txt'));
  const days = loadJSON('days.json', []);
  const sleep = loadJSON('sleep.json', []);
  const known = new Set(days.map(day => day.date));
  const knownSleep = new Set(sleep.map(night => night.date));

  let addedDays = 0;
  let addedSleep = 0;
  const parsed = [];

  for (const name of files) {
    const date = parseFileDate(name);
    if (!date) continue;
    const diary = parseDiary(path.join(sourceDir, name), date);
    parsed.push(diary);
    if (!known.has(date)) {
      days.push({ date: diary.date, title: diary.title, tags: diary.tags, meals: diary.meals, entries: diary.entries });
      known.add(date);
      addedDays += 1;
    }
    if (diary.sleep && !knownSleep.has(date)) {
      sleep.push({ date, ...diary.sleep, recordedOn: iso(new Date(new Date(date).getTime() + 86400000)), source: diary.source });
      knownSleep.add(date);
      addedSleep += 1;
    }
  }

  days.sort((a, b) => a.date.localeCompare(b.date));
  sleep.sort((a, b) => a.date.localeCompare(b.date));

  const dates = days.map(day => day.date);
  const meta = loadJSON('meta.json', {});
  const nextMeta = {
    ...meta,
    updatedAt: new Date().toISOString().replace(/\.\d{3}Z$/, '+08:00'),
    diaryRange: dates.length ? { start: dates[0], end: dates[dates.length - 1] } : meta.diaryRange,
    sleepNightCount: sleep.length
  };

  console.log(`扫描 ${files.length} 个日记文件，识别 ${parsed.length} 天。`);
  console.log(dry ? '[预览模式] 不写入文件' : `新增日记 ${addedDays} 天，新增睡眠 ${addedSleep} 晚。`);
  for (const diary of parsed.slice(-5)) {
    console.log(`  ${diary.date}  ${diary.entries.length} 段 · ${diary.meals.length} 餐 · ${diary.sleep ? `${diary.sleep.minutes} 分钟睡眠` : '无睡眠记录'} · 标题「${diary.title}」`);
  }

  if (dry) return;
  saveJSON('days.json', days);
  saveJSON('sleep.json', sleep);
  saveJSON('meta.json', nextMeta);
  console.log('已写入 assets/data/journal/{days,sleep,meta}.json');
}

main();
