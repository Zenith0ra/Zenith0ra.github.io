(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const scriptURL = document.currentScript.src;
  const dataURL = new URL('../data/journal/', scriptURL);
  const COLORS = ['#d98d70', '#7f9d82', '#9b8cae', '#dbaf58', '#7899aa', '#c77e82', '#a89578', '#8293b5'];
  const WEEKDAYS = ['一', '二', '三', '四', '五', '六', '日'];
  const WEEKDAYS_LONG = ['周一', '周二', '周三', '周四', '周五', '周六', '周日'];
  const PAGE_SIZE = 12;
  const CATEGORY_NAMES = ['餐饮', '游戏消费', '数字服务', '会员服务', '学习', '交通', '购物', '生活', '娱乐', '医疗', '洗衣', '饮水', '生活缴费', '打印', '转账', '党费', '其他', '退款', '收入', '充值', '内部划转'];
  let DB = {};
  let toastTimer;

  const safeStorage = {
    get(key, fallback) {
      try { const value = localStorage.getItem(key); return value ? JSON.parse(value) : fallback; } catch { return fallback; }
    },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* Storage can be unavailable in private mode. */ } }
  };

  const state = {
    route: 'overview',
    diary: { date: '', month: '', topic: '', query: '', mode: 'timeline' },
    ledger: { preset: 'lastWeek', start: '', end: '', direction: 'expense', category: '', source: '', pay: '', merchant: '', query: '', min: '', max: '', compare: 'previous', granularity: 'auto', sort: 't', dir: -1, page: 1 },
    sleep: { preset: 'lastWeek', start: '', end: '', target: safeStorage.get('journal-sleep-target', 8), granularity: 'day' },
    games: { preset: 'all', start: '', end: '', company: '', game: '', kind: '', genre: '', platform: '', source: '', query: '', granularity: 'month', breakdown: 'game', sort: 't', dir: -1, page: 1 },
    ledgerOverrides: safeStorage.get('journal-ledger-overrides', {}),
    budgets: safeStorage.get('journal-budgets', { total: '', categories: {} })
  };

  function escapeHTML(value) {
    return String(value ?? '').replace(/[&<>'"]/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char]));
  }
  function escapeRegExp(value) { return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
  function highlight(value, query) {
    const text = escapeHTML(value);
    if (!query) return text;
    return text.replace(new RegExp(escapeRegExp(escapeHTML(query)), 'ig'), match => `<mark>${match}</mark>`);
  }
  function money(value, sign = false) {
    const number = Number(value) || 0;
    const prefix = sign && number > 0 ? '+' : '';
    return `${prefix}¥${number.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }
  function number(value, digits = 0) { return (Number(value) || 0).toLocaleString('zh-CN', { maximumFractionDigits: digits }); }
  function sum(rows, key = 'amount') { return rows.reduce((total, row) => total + (Number(row[key]) || 0), 0); }
  function average(values) { return values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0; }
  function median(values) {
    if (!values.length) return 0;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  }
  function groupSum(rows, key) {
    const groups = {};
    rows.forEach(row => { const name = row[key] || '未分类'; groups[name] = (groups[name] || 0) + row.amount; });
    return Object.entries(groups).map(([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value);
  }
  function parseDate(value) {
    const [year, month, day] = String(value).slice(0, 10).split('-').map(Number);
    return new Date(year, month - 1, day, 12, 0, 0);
  }
  function iso(date) { return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`; }
  function addDays(date, amount) { const next = new Date(date); next.setDate(next.getDate() + amount); return next; }
  function addMonths(date, amount) { const next = new Date(date); next.setMonth(next.getMonth() + amount); return next; }
  function startOfWeek(date) { const next = new Date(date); const day = next.getDay() || 7; next.setDate(next.getDate() - day + 1); return next; }
  function startOfMonth(date) { return new Date(date.getFullYear(), date.getMonth(), 1, 12); }
  function endOfMonth(date) { return new Date(date.getFullYear(), date.getMonth() + 1, 0, 12); }
  function daysBetween(start, end) { return Math.round((parseDate(end) - parseDate(start)) / 86400000) + 1; }
  function eachDay(start, end) { const result = []; for (let date = parseDate(start); date <= parseDate(end); date = addDays(date, 1)) result.push(iso(date)); return result; }
  function formatDate(date, full = false) {
    const parsed = parseDate(date);
    const weekday = WEEKDAYS_LONG[(parsed.getDay() || 7) - 1];
    return full ? `${parsed.getFullYear()} 年 ${parsed.getMonth() + 1} 月 ${parsed.getDate()} 日 · ${weekday}` : `${parsed.getMonth() + 1} 月 ${parsed.getDate()} 日`;
  }
  function shortDate(date) { const parsed = parseDate(date); return `${String(parsed.getMonth() + 1).padStart(2, '0')}.${String(parsed.getDate()).padStart(2, '0')}`; }
  function duration(minutes, compact = false) {
    const value = Math.round(Number(minutes) || 0);
    const hours = Math.floor(value / 60);
    const rest = value % 60;
    return compact ? `${hours}h ${String(rest).padStart(2, '0')}m` : `${hours} 小时${rest ? ` ${rest} 分` : ''}`;
  }
  function timeToMinutes(time) { const [hours, minutes] = time.split(':').map(Number); return hours * 60 + minutes; }
  function minutesToTime(minutes) { const normalized = ((Math.round(minutes) % 1440) + 1440) % 1440; return `${String(Math.floor(normalized / 60)).padStart(2, '0')}:${String(normalized % 60).padStart(2, '0')}`; }
  function averageBedtime(rows, key) {
    if (!rows.length) return '—';
    const values = rows.map(row => { let minutes = timeToMinutes(row[key]); if (key === 'start' && minutes < 720) minutes += 1440; return minutes; });
    return minutesToTime(average(values));
  }
  function inRange(row, range) { const date = row.date || row.t.slice(0, 10); return date >= range.start && date <= range.end; }
  function dataExtent(rows) {
    const dates = rows.map(row => row.date || row.t.slice(0, 10)).sort();
    return { start: dates[0], end: dates[dates.length - 1] };
  }
  function currentRange(preset, rows, existing) {
    const now = new Date(); now.setHours(12, 0, 0, 0);
    let start; let end;
    if (preset === 'week') { start = startOfWeek(now); end = addDays(start, 6); }
    else if (preset === 'lastWeek') { start = addDays(startOfWeek(now), -7); end = addDays(start, 6); }
    else if (preset === 'month') { start = startOfMonth(now); end = endOfMonth(now); }
    else if (preset === 'lastMonth') { start = addMonths(startOfMonth(now), -1); end = addDays(addMonths(start, 1), -1); }
    else if (preset === '30d') { start = addDays(now, -29); end = now; }
    else if (preset === '90d') { start = addDays(now, -89); end = now; }
    else if (preset === 'year') { start = new Date(now.getFullYear(), 0, 1, 12); end = new Date(now.getFullYear(), 11, 31, 12); }
    else if (preset === 'lastYear') { start = new Date(now.getFullYear() - 1, 0, 1, 12); end = new Date(now.getFullYear() - 1, 11, 31, 12); }
    else if (preset === 'all') return dataExtent(rows);
    else return { start: existing.start, end: existing.end };
    return { start: iso(start), end: iso(end) };
  }
  function previousRange(range, year = false) {
    if (year) return { start: `${Number(range.start.slice(0, 4)) - 1}${range.start.slice(4)}`, end: `${Number(range.end.slice(0, 4)) - 1}${range.end.slice(4)}` };
    const length = daysBetween(range.start, range.end);
    const end = addDays(parseDate(range.start), -1);
    return { start: iso(addDays(end, -length + 1)), end: iso(end) };
  }
  function rangeLabel(range) {
    if (!range.start || !range.end) return '暂无日期';
    if (range.start === range.end) return formatDate(range.start);
    const sameYear = range.start.slice(0, 4) === range.end.slice(0, 4);
    return `${range.start.replaceAll('-', '.')} — ${sameYear ? range.end.slice(5).replace('-', '.') : range.end.replaceAll('-', '.')}`;
  }
  function shiftRange(section, direction) {
    const model = state[section];
    if (model.preset === 'all') return showToast('全部时间无需前后移动');
    const length = daysBetween(model.start, model.end);
    let start = parseDate(model.start); let end = parseDate(model.end);
    if (['week', 'lastWeek'].includes(model.preset)) { start = addDays(start, direction * 7); end = addDays(end, direction * 7); }
    else if (['month', 'lastMonth'].includes(model.preset)) { start = addMonths(start, direction); end = endOfMonth(start); }
    else if (['year', 'lastYear'].includes(model.preset)) { start = new Date(start.getFullYear() + direction, 0, 1, 12); end = new Date(start.getFullYear() + direction, 11, 31, 12); }
    else { start = addDays(start, direction * length); end = addDays(end, direction * length); }
    model.start = iso(start); model.end = iso(end); model.page = 1;
    renderSection(section);
  }
  function setRangeInputs(prefix, range) { $(`#${prefix}-start`).value = range.start; $(`#${prefix}-end`).value = range.end; }
  function markPreset(prefix, preset) { $$(`#${prefix}-presets button`).forEach(button => button.classList.toggle('active', button.dataset.preset === preset)); }
  function applyPreset(section, preset) {
    const rows = section === 'ledger' ? DB.transactions : section === 'games' ? DB.games : DB.sleep;
    const range = currentRange(preset, rows, state[section]);
    Object.assign(state[section], range, { preset, page: 1 });
    renderSection(section);
  }
  function showToast(message) {
    const toast = $('#toast'); toast.textContent = message; toast.classList.add('show');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => toast.classList.remove('show'), 2400);
  }
  function emptyHTML(title = '这一段时间还没有记录', subtitle = '换个日期或筛选条件看看。') {
    return `<div class="empty-state"><strong>${escapeHTML(title)}</strong><span>${escapeHTML(subtitle)}</span></div>`;
  }
  function icon(name) { return `<svg><use href="#i-${name}"/></svg>`; }
  function kpi(label, value, note, iconName = 'more', tone = 'peach', noteClass = '') {
    return `<div class="kpi-card" style="--accent:var(--${tone});--accent-soft:var(--${tone}-soft)"><div class="kpi-label"><span>${label}</span>${icon(iconName)}</div><strong class="kpi-value">${value}</strong><span class="kpi-note ${noteClass}">${note}</span></div>`;
  }
  function delta(current, previous, label = '较上一周期') {
    if (!previous) return `${label}：暂无基数`;
    const change = (current - previous) / previous * 100;
    return `${label} ${change >= 0 ? '+' : ''}${change.toFixed(1)}%`;
  }
  function deltaClass(current, previous) { return current > previous ? 'up' : current < previous ? 'down' : ''; }
  function downloadCSV(filename, headers, rows) {
    const encode = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
    const content = '﻿' + [headers, ...rows].map(row => row.map(encode).join(',')).join('\r\n');
    const blob = new Blob([content], { type: 'text/csv;charset=utf-8' });
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = filename; link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    showToast(`已导出 ${rows.length} 条记录`);
  }
  function populateSelect(selector, values, allLabel) {
    const element = $(selector); const current = element.value;
    element.innerHTML = `<option value="">${allLabel}</option>` + [...new Set(values.filter(Boolean))].sort((a, b) => a.localeCompare(b, 'zh-CN')).map(value => `<option value="${escapeHTML(value)}">${escapeHTML(value)}</option>`).join('');
    element.value = current;
  }
  function pageWindow(current, count) {
    const pages = new Set([1, count, current, current - 1, current + 1].filter(page => page >= 1 && page <= count));
    return [...pages].sort((a, b) => a - b);
  }
  function paginationHTML(model, total) {
    const count = Math.max(1, Math.ceil(total / PAGE_SIZE));
    if (model.page > count) model.page = count;
    const pages = pageWindow(model.page, count);
    let previous = 0;
    const buttons = pages.map(page => { const gap = previous && page - previous > 1 ? '<span>…</span>' : ''; previous = page; return `${gap}<button data-page="${page}" class="${page === model.page ? 'active' : ''}">${page}</button>`; }).join('');
    return `<span>共 ${total} 条 · 第 ${model.page}/${count} 页</span><div class="pagination-buttons"><button data-page="${model.page - 1}" ${model.page === 1 ? 'disabled' : ''}>上一页</button>${buttons}<button data-page="${model.page + 1}" ${model.page === count ? 'disabled' : ''}>下一页</button></div>`;
  }
  function sortRows(rows, model) {
    return [...rows].sort((a, b) => {
      const key = model.sort;
      const left = key === 'amount' ? Number(a[key]) : String(a[key] ?? '');
      const right = key === 'amount' ? Number(b[key]) : String(b[key] ?? '');
      const result = key === 'amount' ? left - right : left.localeCompare(right, 'zh-CN');
      return result * model.dir;
    });
  }

  function niceScale(rawMax, tickCount = 4) {
    if (!(rawMax > 0)) return { max: tickCount, step: 1 };
    const magnitude = Math.pow(10, Math.floor(Math.log10(rawMax / tickCount)));
    const normalized = rawMax / tickCount / magnitude;
    const factor = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 2.5 ? 2.5 : normalized <= 5 ? 5 : 10;
    const step = factor * magnitude;
    return { max: step * tickCount, step };
  }

  function barChart(container, series, options = {}) {
    if (!series.length) { container.innerHTML = '<div class="chart-empty">所选条件下暂无图表数据</div>'; return; }
    const visibleWidth = Math.max(280, container.clientWidth || 640);
    const width = visibleWidth; const height = 250; const left = 48; const right = 12; const top = 20; const bottom = 40;
    const chartWidth = width - left - right; const chartHeight = height - top - bottom;
    const allValues = series.flatMap(item => [item.current || 0, item.previous || 0]);
    const scaleUnit = options.scaleUnit || 1;
    const scale = niceScale(Math.max(options.target || 0, ...allValues, 1) / scaleUnit);
    const maxValue = scale.max * scaleUnit;
    const stepValue = scale.step * scaleUnit;
    const format = options.format || (value => number(value));
    const grid = Array.from({ length: 5 }, (_, index) => {
      const value = stepValue * index; const y = top + chartHeight - chartHeight * index / 4;
      return `<line class="grid-line" x1="${left}" y1="${y}" x2="${width - right}" y2="${y}"/><text x="${left - 8}" y="${y + 3}" text-anchor="end">${format(value)}</text>`;
    }).join('');
    const slot = chartWidth / series.length;
    const hasPrevious = series.some(item => item.previous !== undefined);
    const barWidth = Math.min(hasPrevious ? 18 : 27, slot * (hasPrevious ? .28 : .52));
    const maxLabels = Math.max(3, Math.floor(visibleWidth / 58));
    const stride = Math.max(1, Math.ceil(series.length / maxLabels));
    const labelIndexes = new Set();
    for (let index = 0; index < series.length; index += stride) labelIndexes.add(index);
    const lastIndex = series.length - 1;
    if (!labelIndexes.has(lastIndex)) {
      const previous = Math.max(...labelIndexes);
      if (lastIndex - previous >= stride * 0.65) labelIndexes.add(lastIndex);
      else { labelIndexes.delete(previous); labelIndexes.add(lastIndex); }
    }
    const bars = series.map((item, index) => {
      const center = left + slot * index + slot / 2;
      const currentHeight = Math.max(item.current > 0 ? 2 : 0, item.current / maxValue * chartHeight);
      const previousHeight = Math.max(item.previous > 0 ? 2 : 0, (item.previous || 0) / maxValue * chartHeight);
      const currentX = hasPrevious ? center - barWidth - 2 : center - barWidth / 2;
      const showLabel = labelIndexes.has(index);
      return `${hasPrevious ? `<rect class="bar-previous" x="${center + 2}" y="${top + chartHeight - previousHeight}" width="${barWidth}" height="${previousHeight}" rx="3"><title>${item.label} · 对比 ${format(item.previous || 0)}</title></rect>` : ''}<rect class="${options.barClass || 'bar-current'}" x="${currentX}" y="${top + chartHeight - currentHeight}" width="${barWidth}" height="${currentHeight}" rx="4"><title>${item.label} · ${format(item.current)}</title></rect>${showLabel ? `<text class="axis-label" x="${center}" y="${height - 15}" text-anchor="middle">${escapeHTML(item.shortLabel || item.label)}</text>` : ''}`;
    }).join('');
    const target = options.target ? `<line class="target-line" x1="${left}" y1="${top + chartHeight - options.target / maxValue * chartHeight}" x2="${width - right}" y2="${top + chartHeight - options.target / maxValue * chartHeight}"><title>目标 ${format(options.target)}</title></line>` : '';
    container.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${options.aria || '趋势柱状图'}">${grid}${bars}${target}</svg><div class="chart-legend"><span><i style="background:var(--${options.color || 'peach'})"></i>${options.currentLabel || '当前周期'}</span>${hasPrevious ? '<span><i style="background:var(--line-strong)"></i>对比周期</span>' : ''}${options.target ? '<span><i style="background:var(--sage)"></i>目标线</span>' : ''}</div>`;
  }

  function donutChart(container, groups, options = {}) {
    const total = groups.reduce((sumValue, item) => sumValue + item.value, 0);
    if (!total) { container.innerHTML = '<div class="chart-empty">所选条件下暂无构成数据</div>'; return; }
    const visible = groups.slice(0, 6);
    if (groups.length > 6) visible.push({ name: '其他', value: groups.slice(6).reduce((sumValue, item) => sumValue + item.value, 0) });
    const radius = 45; const circumference = 2 * Math.PI * radius; let offset = 0;
    const circles = visible.map((item, index) => {
      const length = item.value / total * circumference;
      const circle = `<circle cx="60" cy="60" r="${radius}" stroke="${COLORS[index % COLORS.length]}" stroke-dasharray="${length} ${circumference - length}" stroke-dashoffset="${-offset}"><title>${escapeHTML(item.name)} ${options.format ? options.format(item.value) : money(item.value)}</title></circle>`;
      offset += length; return circle;
    }).join('');
    container.innerHTML = `<div class="donut-layout"><div class="donut"><svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="${radius}" stroke="var(--surface-3)"/>${circles}</svg><div class="donut-center"><strong>${options.centerValue || money(total)}</strong><small>${options.centerLabel || '合计'}</small></div></div><div class="donut-legend">${visible.map((item, index) => `<button class="legend-item" data-group="${escapeHTML(item.name)}"><i style="background:${COLORS[index % COLORS.length]}"></i><span>${escapeHTML(item.name)}</span><strong>${options.format ? options.format(item.value) : money(item.value)}</strong><small>${(item.value / total * 100).toFixed(1)}%</small></button>`).join('')}</div></div>`;
    if (options.onSelect) $$('.legend-item', container).forEach(button => button.addEventListener('click', () => options.onSelect(button.dataset.group)));
  }

  function rankingHTML(groups, total, unit = '笔') {
    if (!groups.length) return '<div class="chart-empty">暂无排行数据</div>';
    const maximum = Math.max(...groups.map(item => item.value), 1);
    return groups.slice(0, 7).map((item, index) => `<div class="ranking-item"><div class="ranking-top"><span class="ranking-name">${index + 1}. ${escapeHTML(item.name)}</span><span class="ranking-value">${money(item.value)}</span></div><div class="bar-track"><div class="bar-fill" style="width:${item.value / maximum * 100}%;background:${COLORS[index % COLORS.length]}"></div></div><div class="ranking-meta"><span>${item.count || 0} ${unit}</span><span>${total ? (item.value / total * 100).toFixed(1) : '0.0'}%</span></div></div>`).join('');
  }

  function renderOverview() {
    const week = currentRange('lastWeek', DB.transactions, state.ledger);
    const weekDays = DB.days.filter(day => inRange(day, week));
    const weekSleep = DB.sleep.filter(night => inRange(night, week));
    const weekLedger = ledgerRows(week, true).filter(row => row.direction === 'expense' && !row.refunded && !row.excluded);
    const totalWords = DB.days.reduce((count, day) => count + day.entries.reduce((inner, entry) => inner + entry.text.length, 0), 0);
    $('#overview-stats').innerHTML = [
      ['认真记录', DB.days.length, '篇'], ['写下碎碎念', number(totalWords), '字'],
      ['平均睡眠', weekSleep.length ? duration(average(weekSleep.map(row => row.minutes)), true) : '—', '上周'],
      ['上周花销', money(sum(weekLedger)), `${weekLedger.length} 笔`]
    ].map(([label, value, unit]) => `<div class="mini-stat"><small>${label}</small><strong>${value}</strong><span>${unit}</span></div>`).join('');

    const latest = DB.days[DB.days.length - 1];
    const excerpt = [...latest.entries].sort((a, b) => b.text.length - a.text.length)[0]?.text || latest.entries[0].text;
    $('#latest-day-card').innerHTML = `<span class="paper-date">${formatDate(latest.date, true)}</span><h2>${escapeHTML(latest.title)}</h2><div class="tag-row">${latest.tags.map(tag => `<span class="tag peach">${escapeHTML(tag)}</span>`).join('')}</div><p class="paper-excerpt">${escapeHTML(excerpt)}</p><div class="paper-bottom"><span class="soft-badge">${latest.entries.length} 段原文 · ${latest.meals.length} 餐记录</span><button class="round-link" data-open-day="${latest.date}" aria-label="阅读这一天">${icon('arrow')}</button></div>`;

    $('#week-range-label').textContent = rangeLabel(week);
    $('#overview-week').innerHTML = eachDay(week.start, week.end).map(date => {
      const day = DB.days.find(item => item.date === date); const night = DB.sleep.find(item => item.date === date);
      const spent = sum(weekLedger.filter(row => row.t.startsWith(date)));
      return `<button class="week-day ${day ? 'has-record' : ''}" ${day ? `data-open-day="${date}"` : 'disabled'}><span class="weekday">${WEEKDAYS_LONG[(parseDate(date).getDay() || 7) - 1]}</span><strong>${parseDate(date).getDate()}</strong><small>${night ? duration(night.minutes, true) : '未记录'}</small><small>${spent ? money(spent) : '无支出'}</small><i class="day-dot" ${night && night.minutes >= state.sleep.target * 60 ? 'style="background:var(--honey)"' : ''}></i></button>`;
    }).join('');

    const meals = DB.days.slice().reverse().flatMap(day => day.meals.map(meal => ({ ...meal, date: day.date }))).slice(0, 6);
    $('#overview-meals').innerHTML = meals.map(meal => `<div class="meal-item"><span class="meal-icon">${meal.type.slice(0, 1)}</span><div><small>${shortDate(meal.date)} · ${meal.type}</small><p>${escapeHTML(meal.text)}</p></div></div>`).join('');

    const fragments = DB.days.slice(-3).reverse().map(day => ({ day, entry: [...day.entries].sort((a, b) => b.text.length - a.text.length)[0] }));
    $('#overview-fragments').innerHTML = fragments.map(({ day, entry }) => `<blockquote class="fragment"><p>${escapeHTML(entry.text)}</p><small>${shortDate(day.date)} · ${escapeHTML(entry.topic)}</small></blockquote>`).join('');

    const gameGroups = groupSum(DB.games, 'game'); const total = sum(DB.games);
    $('#overview-games').innerHTML = `<div class="game-snapshot-content"><div class="game-total"><strong>${money(total)}</strong><p>${DB.games.length} 笔消费 · ${new Set(DB.games.map(row => row.game)).size} 款游戏与内容</p></div><div class="game-mini-bars">${gameGroups.slice(0, 4).map((group, index) => `<div><div class="mini-bar-label"><span>${escapeHTML(group.name)}</span><span>${money(group.value)} · ${(group.value / total * 100).toFixed(1)}%</span></div><div class="bar-track"><div class="bar-fill" style="width:${group.value / gameGroups[0].value * 100}%;background:${COLORS[index]}"></div></div></div>`).join('')}</div></div>`;
  }

  function diaryMatches(day) {
    const model = state.diary;
    const haystack = [day.title, ...day.tags, ...day.meals.map(meal => meal.text), ...day.entries.map(entry => entry.text)].join(' ').toLowerCase();
    return (!model.month || day.date.startsWith(model.month)) && (!model.topic || day.tags.includes(model.topic) || day.entries.some(entry => entry.topic === model.topic)) && (!model.query || haystack.includes(model.query.toLowerCase()));
  }
  function renderDiaryCalendar(selectedDate) {
    const date = parseDate(selectedDate); const first = startOfMonth(date); const last = endOfMonth(date);
    const blanks = (first.getDay() || 7) - 1;
    const days = Array.from({ length: blanks }, () => '<span class="calendar-day empty"></span>');
    for (let day = 1; day <= last.getDate(); day++) {
      const current = iso(new Date(date.getFullYear(), date.getMonth(), day, 12));
      const recorded = DB.days.some(item => item.date === current);
      days.push(`<button class="calendar-day ${recorded ? 'recorded' : ''} ${current === selectedDate ? 'selected' : ''}" ${recorded ? `data-open-day="${current}"` : 'disabled'}>${day}</button>`);
    }
    $('#diary-calendar').innerHTML = `<div class="calendar-title"><strong>${date.getFullYear()} 年 ${date.getMonth() + 1} 月</strong><span>有颜色的日子有记录</span></div><div class="calendar-weekdays">${WEEKDAYS.map(day => `<span>${day}</span>`).join('')}</div><div class="calendar-days">${days.join('')}</div>`;
  }
  function renderDiary() {
    const filtered = DB.days.filter(diaryMatches);
    if (!filtered.some(day => day.date === state.diary.date)) state.diary.date = filtered[filtered.length - 1]?.date || '';
    $('#diary-count').textContent = DB.days.length;
    $('#diary-result-count').textContent = `${filtered.length} 篇`;
    $('#date-list').innerHTML = filtered.length ? filtered.slice().reverse().map(day => {
      const night = DB.sleep.find(item => item.date === day.date);
      return `<button class="date-item ${day.date === state.diary.date ? 'active' : ''}" data-diary-date="${day.date}"><span class="date-number"><strong>${parseDate(day.date).getDate()}</strong><small>${WEEKDAYS_LONG[(parseDate(day.date).getDay() || 7) - 1]}</small></span><span class="date-item-copy"><strong>${highlight(day.title, state.diary.query)}</strong><small>${night ? duration(night.minutes, true) : '无睡眠'} · ${day.entries.length} 段</small></span></button>`;
    }).join('') : emptyHTML('没有找到这一页', '试试更短的关键词。');
    if (!state.diary.date) { $('#diary-calendar').innerHTML = ''; $('#diary-paper').innerHTML = emptyHTML(); return; }
    const day = DB.days.find(item => item.date === state.diary.date);
    renderDiaryCalendar(day.date);
    const night = DB.sleep.find(item => item.date === day.date);
    const dailySpend = sum(ledgerRows({ start: day.date, end: day.date }, true).filter(row => row.direction === 'expense' && !row.refunded && !row.excluded));
    const words = day.entries.reduce((count, entry) => count + entry.text.length, 0);
    const entries = day.entries.map(entry => state.diary.mode === 'timeline' ? `<div class="timeline-entry"><span class="timeline-time">${entry.time ? escapeHTML(entry.time) : '·'}</span><div class="timeline-copy"><span class="timeline-topic">${escapeHTML(entry.topic)}</span><p>${highlight(entry.text, state.diary.query)}</p></div></div>` : `<div class="original-entry"><p>${highlight(entry.text, state.diary.query)}</p></div>`).join('');
    $('#diary-paper').innerHTML = `<header class="diary-paper-header"><span class="diary-date-large">${formatDate(day.date, true)}</span><h2>${highlight(day.title, state.diary.query)}</h2><div class="diary-meta"><span>${icon('moon')}${night ? `${night.start} — ${night.end} · ${duration(night.minutes)}` : '这一天没有睡眠数据'}</span><span>${icon('wallet')}${dailySpend ? `当日支出 ${money(dailySpend)}` : '当日无支出记录'}</span><span>${icon('book')}${words} 字</span></div><div class="tag-row" style="margin-top:14px">${day.tags.map(tag => `<span class="tag sage">${escapeHTML(tag)}</span>`).join('')}</div></header>${day.meals.length ? `<div class="diary-meals">${day.meals.map(meal => `<div class="diary-meal"><strong>${meal.type}</strong><p>${highlight(meal.text, state.diary.query)}</p></div>`).join('')}</div>` : ''}<div class="${state.diary.mode === 'timeline' ? 'timeline' : 'timeline original'}">${entries}</div>`;
  }

  function ledgerRows(range = state.ledger, ignoreFilters = false) {
    return DB.transactions.map(row => {
      const override = state.ledgerOverrides[row.id] || {};
      return { ...row, ...override, refunded: row.refunded };
    }).filter(row => {
      if (!inRange(row, range)) return false;
      if (ignoreFilters) return true;
      const model = state.ledger;
      if (model.direction === 'expense' && row.direction !== 'expense') return false;
      if (model.direction === 'income' && row.direction !== 'income') return false;
      if (model.category && row.category !== model.category) return false;
      if (model.source && row.source !== model.source) return false;
      if (model.pay && row.pay !== model.pay) return false;
      if (model.merchant && row.merchant !== model.merchant) return false;
      if (model.min !== '' && row.amount < Number(model.min)) return false;
      if (model.max !== '' && row.amount > Number(model.max)) return false;
      const haystack = `${row.merchant} ${row.product} ${row.category}`.toLowerCase();
      return !model.query || haystack.includes(model.query.toLowerCase());
    });
  }
  function validExpense(rows) { return rows.filter(row => row.direction === 'expense' && !row.refunded && !row.excluded); }
  function shortMerchant(row) {
    const name = row.merchant && row.merchant !== '/' ? row.merchant : (row.product || '未标注');
    return name.length > 12 ? name.slice(0, 12) + '…' : name;
  }
  function validIncome(rows) { return rows.filter(row => row.direction === 'income' && !row.excluded); }
  function autoGranularity(range) {
    const days = daysBetween(range.start, range.end);
    return days <= 45 ? 'day' : days <= 210 ? 'week' : days <= 1100 ? 'month' : 'year';
  }
  function timeSeries(rows, range, granularity, valueSelector) {
    const groups = {};
    rows.forEach(row => {
      const date = row.t.slice(0, 10); let key = date;
      if (granularity === 'week') key = iso(startOfWeek(parseDate(date)));
      if (granularity === 'month') key = date.slice(0, 7) + '-01';
      if (granularity === 'year') key = date.slice(0, 4) + '-01-01';
      groups[key] = (groups[key] || 0) + valueSelector(row);
    });
    return Object.entries(groups).sort(([a], [b]) => a.localeCompare(b)).map(([key, value]) => {
      const label = granularity === 'year' ? key.slice(0, 4)
        : granularity === 'month' ? `${key.slice(2, 4)}.${key.slice(5, 7)}`
          : granularity === 'week' ? `${shortDate(key)} 周` : shortDate(key);
      return { key, label, shortLabel: label, current: value };
    });
  }
  function renderLedgerCalendar(rows) {
    const end = parseDate(state.ledger.end); const first = startOfMonth(end); const last = endOfMonth(end);
    const daily = {};
    validExpense(rows).forEach(row => { const date = row.t.slice(0, 10); daily[date] = (daily[date] || 0) + row.amount; });
    const maximum = Math.max(...Object.values(daily), 0);
    const blanks = (first.getDay() || 7) - 1;
    const cells = Array.from({ length: blanks }, () => '<span class="calendar-day empty"></span>');
    for (let day = 1; day <= last.getDate(); day++) {
      const date = iso(new Date(end.getFullYear(), end.getMonth(), day, 12)); const amount = daily[date] || 0;
      cells.push(`<button class="calendar-day ${amount ? 'has-spend' : ''} ${amount > maximum * .65 && maximum ? 'high-spend' : ''}" ${amount ? `data-ledger-date="${date}"` : 'disabled'}><span>${day}</span><small>${amount ? money(amount) : '—'}</small></button>`);
    }
    $('#calendar-month-label').textContent = `${end.getFullYear()}.${String(end.getMonth() + 1).padStart(2, '0')}`;
    $('#ledger-calendar').innerHTML = `<div class="spend-calendar"><div class="calendar-weekdays">${WEEKDAYS.map(day => `<span>${day}</span>`).join('')}</div><div class="calendar-days">${cells.join('')}</div></div>`;
  }
  function renderBudget() {
    const month = state.ledger.end.slice(0, 7);
    const rows = validExpense(ledgerRows({ start: month + '-01', end: month + '-31' }, true));
    const spent = sum(rows); const budget = Number(state.budgets.total) || 0;
    if (!budget && !Object.values(state.budgets.categories || {}).some(Number)) {
      $('#ledger-budget').innerHTML = emptyHTML('还没有设置预算', '点右上角“设置预算”，给每月花销一条温柔的小栏杆。'); return;
    }
    const percentage = budget ? spent / budget * 100 : 0;
    const tone = percentage > 100 ? 'over' : percentage > 85 ? 'warning' : '';
    let html = `<div class="budget-summary"><div class="budget-number"><small>${month.replace('-', ' 年 ')} 月已花</small><strong>${money(spent)}</strong><small>${budget ? `总预算 ${money(budget)}` : '未设置总预算'}</small></div><div><div class="budget-progress"><span class="${tone}" style="width:${Math.min(percentage, 100)}%"></span></div><div class="budget-caption"><span>${budget ? `已使用 ${percentage.toFixed(1)}%` : '仅查看分类预算'}</span><span>${budget ? (budget - spent >= 0 ? `还可花 ${money(budget - spent)}` : `超出 ${money(spent - budget)}`) : ''}</span></div></div></div>`;
    const categoryRows = Object.entries(state.budgets.categories || {}).filter(([, value]) => Number(value) > 0).map(([category, value]) => {
      const actual = sum(rows.filter(row => row.category === category)); const ratio = actual / Number(value) * 100;
      return `<div><div class="ranking-top"><span>${escapeHTML(category)}</span><span>${money(actual)} / ${money(Number(value))}</span></div><div class="budget-progress"><span class="${ratio > 100 ? 'over' : ratio > 85 ? 'warning' : ''}" style="width:${Math.min(ratio, 100)}%"></span></div></div>`;
    }).join('');
    if (categoryRows) html += `<div class="budget-categories">${categoryRows}</div>`;
    $('#ledger-budget').innerHTML = html;
  }
  function renderLedger() {
    const model = state.ledger;
    setRangeInputs('ledger', model); markPreset('ledger', model.preset);
    $('#ledger-period-label').textContent = rangeLabel(model);
    const rows = ledgerRows(); const expenses = validExpense(rows); const incomes = validIncome(rows);
    const compareRange = previousRange(model, model.compare === 'year');
    const compareRows = model.compare === 'none' ? [] : ledgerRows(compareRange);
    const compareExpenses = validExpense(compareRows); const compareIncomes = validIncome(compareRows);
    const spent = sum(expenses); const earned = sum(incomes); const previousSpent = sum(compareExpenses);
    const activeDays = new Set(expenses.map(row => row.t.slice(0, 10))).size;
    const largest = expenses.length ? Math.max(...expenses.map(row => row.amount)) : 0;
    const dailyTotals = {};
    expenses.forEach(row => { const date = row.t.slice(0, 10); dailyTotals[date] = (dailyTotals[date] || 0) + row.amount; });
    const peakDay = Object.entries(dailyTotals).sort((a, b) => b[1] - a[1])[0];
    const expenseOnly = model.direction === 'expense';
    const incomeKpi = expenseOnly
      ? kpi('支出笔数', `${expenses.length} 笔`, expenses.length ? `平均每笔 ${money(spent / expenses.length)}` : '暂无支出', 'wallet', 'sage')
      : kpi('周期收入', money(earned), model.compare === 'none' ? `${incomes.length} 笔收入` : delta(earned, sum(compareIncomes), model.compare === 'year' ? '较去年同期' : '较上一周期'), 'download', 'sage');
    const balanceKpi = expenseOnly
      ? kpi('最高单日', money(peakDay ? peakDay[1] : 0), peakDay ? `${shortDate(peakDay[0])} 这一天花得最多` : '暂无支出', 'calendar', 'rose')
      : kpi('结余', money(earned - spent, true), `${expenses.length} 笔支出 · ${incomes.length} 笔收入`, 'check', earned - spent >= 0 ? 'sage' : 'rose');
    const largestRow = expenses.find(row => row.amount === largest);
    $('#ledger-kpis').innerHTML = [
      kpi('周期支出', money(spent), delta(spent, previousSpent, model.compare === 'year' ? '较去年同期' : '较上一周期'), 'wallet', 'peach', deltaClass(spent, previousSpent)),
      incomeKpi,
      balanceKpi,
      kpi('日均支出', money(spent / Math.max(daysBetween(model.start, model.end), 1)), `${activeDays} 天有消费`, 'calendar', 'lavender'),
      kpi('单笔最高', money(largest), largestRow ? `${shortDate(largestRow.t.slice(0, 10))} · ${shortMerchant(largestRow)}` : '暂无支出', 'more', 'honey')
    ].join('');
    const granularity = model.granularity === 'auto' ? autoGranularity(model) : model.granularity;
    $('#ledger-granularity').value = model.granularity;
    const currentSeries = timeSeries(expenses, model, granularity, row => row.amount);
    const previousSeries = timeSeries(compareExpenses, compareRange, granularity, row => row.amount);
    currentSeries.forEach((item, index) => { if (model.compare !== 'none') item.previous = previousSeries[index]?.current || 0; });
    barChart($('#ledger-trend'), currentSeries, { format: value => value >= 1000 ? `¥${number(value / 1000, 1)}k` : `¥${number(value)}`, aria: '账单支出趋势', currentLabel: rangeLabel(model) });
    const categories = groupSum(expenses, 'category');
    donutChart($('#ledger-categories'), categories, { centerValue: money(spent), centerLabel: '周期支出', onSelect: group => { if ($$('#ledger-category option').some(option => option.value === group)) { model.category = group; $('#ledger-category').value = group; model.page = 1; renderLedger(); } } });
    renderLedgerCalendar(expenses);
    const merchantMap = {};
    expenses.forEach(row => { const name = row.merchant || '未标注商户'; if (!merchantMap[name]) merchantMap[name] = { name, value: 0, count: 0 }; merchantMap[name].value += row.amount; merchantMap[name].count++; });
    const merchants = Object.values(merchantMap).sort((a, b) => b.value - a.value);
    $('#ledger-merchants').innerHTML = rankingHTML(merchants, spent);
    renderBudget();
    const sorted = sortRows(rows, model);
    $('#ledger-count').textContent = `${sorted.length} 笔 · 净支出 ${money(spent - earned)}`;
    const pageRows = sorted.slice((model.page - 1) * PAGE_SIZE, model.page * PAGE_SIZE);
    $('#ledger-rows').innerHTML = pageRows.length ? pageRows.map(row => {
      const excluded = row.excluded || row.refunded;
      const typeName = row.direction === 'expense' ? '支出' : row.direction === 'income' ? '收入' : row.direction === 'topup' ? '充值' : row.direction === 'refund' ? '退款' : '内部划转';
      return `<tr data-transaction-id="${escapeHTML(row.id)}" class="${excluded ? 'excluded-row' : ''}"><td><span class="cell-title">${row.t.slice(0, 10)}</span><span class="cell-subtitle">${row.t.slice(11, 16)} · ${typeName}</span></td><td><span class="cell-title" title="${escapeHTML(row.product)}">${escapeHTML(row.merchant)}</span><span class="cell-subtitle">${escapeHTML(row.product)}</span></td><td><span class="tag ${row.category === '游戏' ? 'lavender' : row.category === '餐饮' ? 'peach' : 'sage'}">${escapeHTML(row.category)}</span>${row.refunded ? '<span class="cell-subtitle">已全额退款</span>' : row.excluded ? '<span class="cell-subtitle">本机不计入</span>' : ''}</td><td><span class="cell-title">${escapeHTML(row.source)}</span><span class="cell-subtitle">${escapeHTML(row.pay)}</span></td><td class="num amount-cell ${row.direction === 'income' ? 'income-cell' : ''}">${row.direction === 'income' ? '+' : row.direction === 'expense' ? '−' : ''}${money(row.amount)}</td></tr>`;
    }).join('') : `<tr><td colspan="5">${emptyHTML()}</td></tr>`;
    $('#ledger-pagination').innerHTML = paginationHTML(model, sorted.length);
    ['category', 'source', 'pay', 'merchant'].forEach(key => { $(`#ledger-${key}`).value = model[key]; });
    $('#ledger-direction').value = model.direction; $('#ledger-query').value = model.query; $('#ledger-min').value = model.min; $('#ledger-max').value = model.max; $('#ledger-compare').value = model.compare;
  }

  function sleepRows(range = state.sleep) { return DB.sleep.filter(row => inRange(row, range)).sort((a, b) => a.date.localeCompare(b.date)); }
  function renderSleep() {
    const model = state.sleep; setRangeInputs('sleep', model); markPreset('sleep', model.preset);
    $('#sleep-target').value = model.target; $('#sleep-granularity').value = model.granularity;
    const rows = sleepRows(); const targetMinutes = model.target * 60;
    const previous = sleepRows(previousRange(model)); const values = rows.map(row => row.minutes);
    const avg = average(values); const previousAvg = average(previous.map(row => row.minutes));
    const met = rows.filter(row => row.minutes >= targetMinutes).length;
    const debt = rows.reduce((total, row) => total + Math.max(targetMinutes - row.minutes, 0), 0);
    $('#sleep-kpis').innerHTML = [
      kpi('平均睡眠', rows.length ? duration(avg) : '—', delta(avg, previousAvg, '较上一周期'), 'moon', 'lavender', avg < previousAvg ? 'up' : 'down'),
      kpi('时长中位数', rows.length ? duration(median(values)) : '—', rows.length ? `最长 ${duration(Math.max(...values), true)}` : '暂无记录', 'more', 'blue'),
      kpi('平均入睡', averageBedtime(rows, 'start'), `平均起床 ${averageBedtime(rows, 'end')}`, 'moon', 'honey'),
      kpi('目标达成', rows.length ? `${(met / rows.length * 100).toFixed(0)}%` : '—', `${met}/${rows.length} 晚达到 ${model.target} 小时`, 'check', 'sage'),
      kpi('相对目标缺口', rows.length ? duration(debt) : '—', `${rows.filter(row => row.minutes < 360).length} 晚不足 6 小时`, 'calendar', 'peach')
    ].join('');
    if (rows.length) {
      const latest = rows[rows.length - 1]; const shortest = rows.reduce((a, b) => a.minutes < b.minutes ? a : b);
      $('#sleep-insight').innerHTML = `<span class="moon-badge">${icon('moon')}</span><p>这段时间平均入睡在 <strong>${averageBedtime(rows, 'start')}</strong>，平均睡 <strong>${duration(avg)}</strong>。${avg >= targetMinutes ? '平均时长已经达到你的目标。' : `距离每晚 ${model.target} 小时的目标，平均还差 ${duration(targetMinutes - avg)}。`}最短的一晚是 ${shortDate(shortest.date)}，睡了 ${duration(shortest.minutes)}。</p>`;
    } else $('#sleep-insight').innerHTML = `<span class="moon-badge">${icon('moon')}</span><p>所选日期还没有睡眠记录。每天第一行写下“昨日睡眠”，这里就会自动多一颗月亮。</p>`;
    $('#sleep-previous-label').textContent = previous.length ? `上一周期平均 ${duration(previousAvg, true)}` : '上一周期暂无数据';
    let series;
    if (model.granularity === 'day') series = rows.map(row => ({ label: shortDate(row.date), current: row.minutes }));
    else {
      const groups = {};
      rows.forEach(row => { const key = model.granularity === 'week' ? iso(startOfWeek(parseDate(row.date))) : row.date.slice(0, 7) + '-01'; (groups[key] ||= []).push(row.minutes); });
      series = Object.entries(groups).sort().map(([key, group]) => ({ label: model.granularity === 'week' ? `${shortDate(key)} 周` : `${Number(key.slice(5, 7))}月`, current: average(group) }));
    }
    barChart($('#sleep-duration-chart'), series, { scaleUnit: 60, format: value => `${(value / 60).toFixed(1)}h`, target: model.granularity === 'day' ? targetMinutes : undefined, color: 'lavender', barClass: 'bar-sleep', currentLabel: '睡眠时长', aria: '睡眠时长统计' });
    const weekdayGroups = WEEKDAYS_LONG.map((name, index) => {
      const group = rows.filter(row => ((parseDate(row.date).getDay() || 7) - 1) === index).map(row => row.minutes);
      return { name, value: average(group), count: group.length };
    });
    const maxWeekday = Math.max(...weekdayGroups.map(item => item.value), 1);
    $('#sleep-weekday').innerHTML = weekdayGroups.map(item => `<div class="sleep-row"><span>${item.name}</span><div class="sleep-track"><i style="width:${item.value / maxWeekday * 100}%"></i></div><strong>${item.count ? duration(item.value, true) : '—'}</strong></div>`).join('');
    const timelineRows = rows.slice(-14);
    $('#sleep-timeline').innerHTML = timelineRows.length ? `<div class="sleep-timeline-chart"><div class="sleep-axis"><span></span><div><span>18:00</span><span>00:00</span><span>06:00</span><span>12:00</span></div><span></span></div>${timelineRows.map(row => {
      const start = timeToMinutes(row.start); const end = timeToMinutes(row.end);
      const normalizedStart = start >= 1080 ? start - 1080 : start + 360;
      const normalizedEnd = end >= 1080 ? end - 1080 : end + 360;
      const left = Math.max(0, Math.min(100, normalizedStart / 1080 * 100)); const width = Math.max(1, Math.min(100 - left, (normalizedEnd - normalizedStart) / 1080 * 100));
      return `<div class="sleep-night"><span class="sleep-night-label">${shortDate(row.date)}</span><div class="sleep-night-track"><i class="sleep-night-bar" style="left:${left}%;width:${width}%"></i></div><span class="sleep-night-time">${row.start}–${row.end}</span></div>`;
    }).join('')}</div>` : '<div class="chart-empty">暂无入睡与起床轨迹</div>';
    const bins = [{ name: '不足 6h', test: value => value < 360 }, { name: '6–7h', test: value => value >= 360 && value < 420 }, { name: '7–8h', test: value => value >= 420 && value < 480 }, { name: '8–9h', test: value => value >= 480 && value < 540 }, { name: '9h 以上', test: value => value >= 540 }];
    const binGroups = bins.map(bin => ({ name: bin.name, value: rows.filter(row => bin.test(row.minutes)).length }));
    donutChart($('#sleep-distribution'), binGroups, { centerValue: `${rows.length} 晚`, centerLabel: '有效记录', format: value => `${value} 晚` });
    $('#sleep-count').textContent = `${rows.length} 晚`;
    $('#sleep-rows').innerHTML = rows.length ? rows.slice().reverse().map(row => `<tr><td>${formatDate(row.date, true)}</td><td>${row.start}</td><td>${row.end}</td><td class="amount-cell">${duration(row.minutes)}</td><td class="${row.minutes >= targetMinutes ? 'income-cell' : ''}">${row.minutes >= targetMinutes ? '+' : '−'}${duration(Math.abs(row.minutes - targetMinutes), true)}</td><td><span class="cell-title">${escapeHTML(row.source)}</span><span class="cell-subtitle">记录于 ${row.recordedOn}</span></td></tr>`).join('') : `<tr><td colspan="6">${emptyHTML()}</td></tr>`;
  }

  function gameRows(range = state.games, ignoreDate = false) {
    const model = state.games;
    return DB.games.filter(row => {
      if (!ignoreDate && !inRange(row, range)) return false;
      return (!model.company || row.company === model.company) && (!model.game || row.game === model.game) && (!model.kind || row.kind === model.kind) && (!model.genre || row.genre === model.genre) && (!model.platform || row.platform === model.platform) && (!model.source || row.source === model.source) && (!model.query || `${row.game} ${row.product} ${row.company}`.toLowerCase().includes(model.query.toLowerCase()));
    });
  }
  function renderGames() {
    const model = state.games; setRangeInputs('games', model); markPreset('games', model.preset);
    $('#games-period-label').textContent = rangeLabel(model);
    const rows = gameRows(); const total = sum(rows); const previous = gameRows(previousRange(model));
    const previousTotal = sum(previous); const activeMonths = new Set(rows.map(row => row.t.slice(0, 7))).size;
    const largest = rows.length ? Math.max(...rows.map(row => row.amount)) : 0;
    $('#games-kpis').innerHTML = [
      kpi('游戏总消费', money(total), delta(total, previousTotal, '较上一周期'), 'game', 'peach', deltaClass(total, previousTotal)),
      kpi('消费笔数', `${rows.length} 笔`, `平均每笔 ${rows.length ? money(total / rows.length) : '—'}`, 'more', 'sage'),
      kpi('有消费月均', money(activeMonths ? total / activeMonths : 0), `${activeMonths} 个月有消费`, 'calendar', 'lavender'),
      kpi('单笔最高', money(largest), rows.length ? rows.find(row => row.amount === largest).product : '暂无记录', 'more', 'honey'),
      kpi('覆盖游戏', `${new Set(rows.map(row => row.game)).size} 款`, `${new Set(rows.map(row => row.company)).size} 个公司 / 品牌`, 'game', 'blue')
    ].join('');
    const gameMap = {};
    rows.forEach(row => { if (!gameMap[row.game]) gameMap[row.game] = { name: row.game, value: 0, count: 0, company: row.company }; gameMap[row.game].value += row.amount; gameMap[row.game].count++; });
    const topGames = Object.values(gameMap).sort((a, b) => b.value - a.value);
    $('#game-podium').innerHTML = topGames.length ? topGames.slice(0, 3).map((game, index) => `<article class="podium-card"><span class="podium-rank">0${index + 1}</span><small>${escapeHTML(game.company)}</small><h3 title="${escapeHTML(game.name)}">${escapeHTML(game.name)}</h3><strong>${money(game.value)}</strong><div class="podium-meta"><span>${game.count} 笔</span><span>占 ${(game.value / total * 100).toFixed(1)}%</span></div></article>`).join('') : emptyHTML();
    const series = timeSeries(rows, model, model.granularity, row => row.amount);
    barChart($('#games-trend'), series, { format: value => value >= 1000 ? `¥${number(value / 1000, 1)}k` : `¥${number(value)}`, currentLabel: '游戏消费', aria: '游戏消费时间线' });
    const groups = groupSum(rows, model.breakdown);
    donutChart($('#games-composition'), groups, { centerValue: money(total), centerLabel: '当前筛选', onSelect: group => { if (group === '其他') return; model[model.breakdown] = group; model.page = 1; renderGames(); } });
    const allYears = gameRows(model, true); const yearGroups = groupSum(allYears.map(row => ({ ...row, year: row.t.slice(0, 4) })), 'year');
    const maxYear = Math.max(...yearGroups.map(group => group.value), 1);
    $('#games-years').innerHTML = yearGroups.length ? `<div class="year-bars">${yearGroups.map((group, index) => { const previousYear = yearGroups[index - 1]?.value || 0; return `<div class="year-row"><span>${group.name}</span><div class="bar-track"><div class="bar-fill" style="width:${group.value / maxYear * 100}%;background:${COLORS[index % COLORS.length]}"></div></div><strong>${money(group.value)}</strong><small>${previousYear ? `${group.value >= previousYear ? '+' : ''}${((group.value - previousYear) / previousYear * 100).toFixed(0)}%` : '首年'}</small></div>`; }).join('')}</div>` : '<div class="chart-empty">暂无年度数据</div>';
    const topRows = [...rows].sort((a, b) => b.amount - a.amount).slice(0, 7).map(row => ({ name: row.product, value: row.amount, count: 1 }));
    $('#games-top').innerHTML = rankingHTML(topRows, total, '笔');
    const sorted = sortRows(rows, model);
    $('#games-count').textContent = `${rows.length} 笔 · ${money(total)}`;
    const pageRows = sorted.slice((model.page - 1) * PAGE_SIZE, model.page * PAGE_SIZE);
    $('#games-rows').innerHTML = pageRows.length ? pageRows.map(row => `<tr><td><span class="cell-title">${row.t.slice(0, 10)}</span><span class="cell-subtitle">${row.t.slice(11, 16) || '日期精确到日'}</span></td><td><span class="cell-title">${escapeHTML(row.game)}</span><span class="cell-subtitle">${escapeHTML(row.genre)}</span></td><td>${escapeHTML(row.company)}</td><td><span class="cell-title" title="${escapeHTML(row.product)}">${escapeHTML(row.product)}</span><span class="cell-subtitle"><span class="tag lavender">${escapeHTML(row.kind)}</span></span></td><td><span class="cell-title">${escapeHTML(row.platform)}</span><span class="cell-subtitle">${escapeHTML(row.source)} · ${escapeHTML(row.pay)}</span></td><td class="num amount-cell">${money(row.amount)}</td></tr>`).join('') : `<tr><td colspan="6">${emptyHTML()}</td></tr>`;
    $('#games-pagination').innerHTML = paginationHTML(model, rows.length);
    ['company', 'game', 'kind', 'genre', 'platform', 'source'].forEach(key => { $(`#games-${key}`).value = model[key]; });
    $('#games-query').value = model.query; $('#games-granularity').value = model.granularity; $('#games-breakdown').value = model.breakdown;
  }

  function renderSection(section) {
    if (section === 'overview') renderOverview();
    if (section === 'days') renderDiary();
    if (section === 'ledger') renderLedger();
    if (section === 'sleep') renderSleep();
    if (section === 'games') renderGames();
  }
  function navigate(route, updateHash = true) {
    if (!['overview', 'days', 'ledger', 'sleep', 'games'].includes(route)) route = 'overview';
    state.route = route;
    $$('.view').forEach(view => view.classList.toggle('active', view.id === `view-${route}`));
    $$('.nav-item').forEach(button => button.classList.toggle('active', button.dataset.route === route));
    if (updateHash) history.replaceState(null, '', `#${route}`);
    renderSection(route); window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function openTransaction(id) {
    const row = ledgerRows({ start: '0000-01-01', end: '9999-12-31' }, true).find(item => item.id === id);
    if (!row) return;
    $('#transaction-dialog').dataset.id = id;
    $('#transaction-detail').innerHTML = `<div class="detail-amount">${row.direction === 'income' ? '+' : '−'}${money(row.amount)}</div><div class="detail-grid"><div><small>商户</small><span>${escapeHTML(row.merchant)}</span></div><div><small>时间</small><span>${escapeHTML(row.t)}</span></div><div><small>商品 / 事件</small><span>${escapeHTML(row.product)}</span></div><div><small>渠道 / 支付</small><span>${escapeHTML(row.source)} · ${escapeHTML(row.pay)}</span></div><div><small>原始分类</small><span>${escapeHTML(row.category)}</span></div><div><small>状态</small><span>${escapeHTML(row.status)}${row.refunded ? ' · 已全额退款' : ''}</span></div></div>`;
    $('#transaction-category').innerHTML = CATEGORY_NAMES.map(category => `<option value="${category}">${category}</option>`).join('');
    $('#transaction-category').value = row.category; $('#transaction-excluded').checked = Boolean(row.excluded);
    $('#transaction-dialog').showModal();
  }
  function openBudget() {
    $('#budget-total').value = state.budgets.total || '';
    const categories = [...new Set(DB.transactions.filter(row => row.direction === 'expense').map(row => row.category))];
    $('#budget-category-inputs').innerHTML = categories.map(category => `<label class="budget-input-row"><span>${escapeHTML(category)}月预算</span><input type="number" min="0" step="10" data-budget-category="${escapeHTML(category)}" value="${state.budgets.categories?.[category] || ''}" placeholder="不设置"></label>`).join('');
    $('#budget-dialog').showModal();
  }

  function bindEvents() {
    $$('.nav-item').forEach(button => button.addEventListener('click', () => navigate(button.dataset.route)));
    document.addEventListener('click', event => {
      const go = event.target.closest('[data-go]'); if (go) navigate(go.dataset.go);
      const openDay = event.target.closest('[data-open-day]');
      if (openDay) { state.diary.date = openDay.dataset.openDay; state.diary.month = ''; state.diary.topic = ''; state.diary.query = ''; $('#diary-search').value = ''; $('#diary-month').value = ''; $('#diary-topic').value = ''; navigate('days'); }
      const diaryDate = event.target.closest('[data-diary-date]'); if (diaryDate) { state.diary.date = diaryDate.dataset.diaryDate; renderDiary(); }
      const ledgerDate = event.target.closest('[data-ledger-date]'); if (ledgerDate) { Object.assign(state.ledger, { preset: 'custom', start: ledgerDate.dataset.ledgerDate, end: ledgerDate.dataset.ledgerDate, page: 1 }); renderLedger(); }
      const transaction = event.target.closest('[data-transaction-id]'); if (transaction) openTransaction(transaction.dataset.transactionId);
    });
    $('#theme-toggle').addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next; safeStorage.set('journal-theme', next);
    });
    window.addEventListener('hashchange', () => navigate(location.hash.slice(1), false));

    $('#diary-search').addEventListener('input', event => { state.diary.query = event.target.value.trim(); renderDiary(); });
    $('#diary-topic').addEventListener('change', event => { state.diary.topic = event.target.value; renderDiary(); });
    $('#diary-month').addEventListener('change', event => { state.diary.month = event.target.value; renderDiary(); });
    $$('#diary-mode button').forEach(button => button.addEventListener('click', () => { state.diary.mode = button.dataset.mode; $$('#diary-mode button').forEach(item => item.classList.toggle('active', item === button)); renderDiary(); }));

    $$('#ledger-presets button').forEach(button => button.addEventListener('click', () => applyPreset('ledger', button.dataset.preset)));
    $('#ledger-prev').addEventListener('click', () => shiftRange('ledger', -1)); $('#ledger-next').addEventListener('click', () => shiftRange('ledger', 1));
    ['start', 'end'].forEach(key => $(`#ledger-${key}`).addEventListener('change', event => { state.ledger[key] = event.target.value; state.ledger.preset = 'custom'; state.ledger.page = 1; renderLedger(); }));
    ['direction', 'category', 'source', 'pay', 'merchant', 'compare'].forEach(key => $(`#ledger-${key}`).addEventListener('change', event => { state.ledger[key] = event.target.value; state.ledger.page = 1; renderLedger(); }));
    ['query', 'min', 'max'].forEach(key => $(`#ledger-${key}`).addEventListener('input', event => { state.ledger[key] = event.target.value.trim(); state.ledger.page = 1; renderLedger(); }));
    $('#ledger-granularity').addEventListener('change', event => { state.ledger.granularity = event.target.value; renderLedger(); });
    $('#ledger-more-toggle').addEventListener('click', () => { $('#ledger-extra').hidden = !$('#ledger-extra').hidden; });
    $('#ledger-reset').addEventListener('click', () => { Object.assign(state.ledger, { category: '', source: '', pay: '', merchant: '', query: '', min: '', max: '', direction: 'expense', page: 1 }); renderLedger(); });
    $$('[data-ledger-sort]').forEach(header => header.addEventListener('click', () => { const key = header.dataset.ledgerSort; state.ledger.dir = state.ledger.sort === key ? -state.ledger.dir : -1; state.ledger.sort = key; renderLedger(); }));
    $('#ledger-pagination').addEventListener('click', event => { const button = event.target.closest('[data-page]'); if (button && !button.disabled) { state.ledger.page = Number(button.dataset.page); renderLedger(); } });
    $('#ledger-export').addEventListener('click', () => { const rows = sortRows(ledgerRows(), state.ledger); downloadCSV(`小日子账单_${state.ledger.start}_${state.ledger.end}.csv`, ['交易ID', '时间', '商户', '商品/事件', '分类', '收支类型', '金额', '渠道', '支付方式', '状态', '已退款', '本机不计入'], rows.map(row => [row.id, row.t, row.merchant, row.product, row.category, row.direction, row.amount, row.source, row.pay, row.status, row.refunded ? '是' : '否', row.excluded ? '是' : '否'])); });
    $('#transaction-save').addEventListener('click', event => { event.preventDefault(); const id = $('#transaction-dialog').dataset.id; state.ledgerOverrides[id] = { category: $('#transaction-category').value, excluded: $('#transaction-excluded').checked }; safeStorage.set('journal-ledger-overrides', state.ledgerOverrides); $('#transaction-dialog').close(); renderLedger(); showToast('已保存本机分类设置'); });
    $('#budget-settings').addEventListener('click', openBudget);
    $('#budget-save').addEventListener('click', event => { event.preventDefault(); const categories = {}; $$('[data-budget-category]').forEach(input => { if (input.value) categories[input.dataset.budgetCategory] = Number(input.value); }); state.budgets = { total: $('#budget-total').value ? Number($('#budget-total').value) : '', categories }; safeStorage.set('journal-budgets', state.budgets); $('#budget-dialog').close(); renderBudget(); showToast('预算已保存在当前浏览器'); });

    $$('#sleep-presets button').forEach(button => button.addEventListener('click', () => applyPreset('sleep', button.dataset.preset)));
    ['start', 'end'].forEach(key => $(`#sleep-${key}`).addEventListener('change', event => { state.sleep[key] = event.target.value; state.sleep.preset = 'custom'; renderSleep(); }));
    $('#sleep-granularity').addEventListener('change', event => { state.sleep.granularity = event.target.value; renderSleep(); });
    $('#sleep-target').addEventListener('change', event => { state.sleep.target = Math.max(4, Math.min(12, Number(event.target.value) || 8)); safeStorage.set('journal-sleep-target', state.sleep.target); renderSleep(); });
    $('#sleep-export').addEventListener('click', () => { const rows = sleepRows(); downloadCSV(`小日子睡眠_${state.sleep.start}_${state.sleep.end}.csv`, ['睡眠日期', '入睡', '起床', '时长（分钟）', '时长', '记录日期', '来源文件'], rows.map(row => [row.date, row.start, row.end, row.minutes, duration(row.minutes), row.recordedOn, row.source])); });

    $$('#games-presets button').forEach(button => button.addEventListener('click', () => { if (button.dataset.preset === 'custom') { state.games.preset = 'custom'; markPreset('games', 'custom'); $('#games-start').focus(); } else applyPreset('games', button.dataset.preset); }));
    $('#games-prev').addEventListener('click', () => shiftRange('games', -1)); $('#games-next').addEventListener('click', () => shiftRange('games', 1));
    ['start', 'end'].forEach(key => $(`#games-${key}`).addEventListener('change', event => { state.games[key] = event.target.value; state.games.preset = 'custom'; state.games.page = 1; renderGames(); }));
    ['company', 'game', 'kind', 'genre', 'platform', 'source'].forEach(key => $(`#games-${key}`).addEventListener('change', event => { state.games[key] = event.target.value; state.games.page = 1; renderGames(); }));
    $('#games-query').addEventListener('input', event => { state.games.query = event.target.value.trim(); state.games.page = 1; renderGames(); });
    $('#games-granularity').addEventListener('change', event => { state.games.granularity = event.target.value; renderGames(); });
    $('#games-breakdown').addEventListener('change', event => { state.games.breakdown = event.target.value; renderGames(); });
    $('#games-reset').addEventListener('click', () => { Object.assign(state.games, { company: '', game: '', kind: '', genre: '', platform: '', source: '', query: '', page: 1 }); renderGames(); });
    $$('[data-games-sort]').forEach(header => header.addEventListener('click', () => { const key = header.dataset.gamesSort; state.games.dir = state.games.sort === key ? -state.games.dir : -1; state.games.sort = key; renderGames(); }));
    $('#games-pagination').addEventListener('click', event => { const button = event.target.closest('[data-page]'); if (button && !button.disabled) { state.games.page = Number(button.dataset.page); renderGames(); } });
    $('#games-export').addEventListener('click', () => { const rows = sortRows(gameRows(), state.games); downloadCSV(`小日子游戏消费_${state.games.start}_${state.games.end}.csv`, ['时间', '游戏', '公司', '游戏类型', '消费类型', '商品', '金额', '平台', '来源', '支付方式', '置信度'], rows.map(row => [row.t, row.game, row.company, row.genre, row.kind, row.product, row.amount, row.platform, row.source, row.pay, row.confidence])); });
  }

  async function loadJSON(name) {
    const response = await fetch(new URL(`${name}.json`, dataURL));
    if (!response.ok) throw new Error(`${name}.json 加载失败（${response.status}）`);
    return response.json();
  }
  async function init() {
    try {
      const savedTheme = safeStorage.get('journal-theme', null);
      document.documentElement.dataset.theme = savedTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
      const [meta, days, sleep, transactionData, games] = await Promise.all(['meta', 'days', 'sleep', 'transactions', 'games'].map(loadJSON));
      const transactions = Array.isArray(transactionData) ? transactionData : transactionData.rows.map(values => Object.fromEntries(transactionData.columns.map((column, index) => [column, values[index]])));
      DB = { meta, days: days.sort((a, b) => a.date.localeCompare(b.date)), sleep, transactions, games };
      state.diary.date = DB.days.at(-1)?.date || '';
      Object.assign(state.ledger, currentRange('lastWeek', DB.transactions, state.ledger));
      Object.assign(state.sleep, currentRange('lastWeek', DB.sleep, state.sleep));
      Object.assign(state.games, currentRange('all', DB.games, state.games));
      populateSelect('#diary-topic', DB.days.flatMap(day => [...day.tags, ...day.entries.map(entry => entry.topic)]), '全部主题');
      populateSelect('#diary-month', DB.days.map(day => day.date.slice(0, 7)), '全部月份');
      populateSelect('#ledger-category', DB.transactions.map(row => row.category), '全部分类');
      populateSelect('#ledger-source', DB.transactions.map(row => row.source), '全部渠道');
      populateSelect('#ledger-pay', DB.transactions.map(row => row.pay), '全部方式');
      populateSelect('#ledger-merchant', DB.transactions.map(row => row.merchant), '全部商户');
      ['company', 'game', 'kind', 'genre', 'platform', 'source'].forEach(key => populateSelect(`#games-${key}`, DB.games.map(row => row[key]), { company: '全部公司', game: '全部游戏', kind: '全部消费类型', genre: '全部游戏类型', platform: '全部平台', source: '全部来源' }[key]));
      const updated = new Date(meta.updatedAt);
      $('#updated-label').textContent = `更新至 ${updated.getMonth() + 1} 月 ${updated.getDate()} 日`;
      $('#current-date-label').textContent = `${new Date().getFullYear()} · 认真生活，也认真记录`;
      $('#loading-screen').hidden = true; $('#app-content').hidden = false;
      bindEvents(); navigate(location.hash.slice(1) || 'overview', false);
    } catch (error) {
      console.error(error); $('#loading-screen').hidden = true; $('#error-screen').hidden = false; $('#error-message').textContent = `${error.message}。请通过网站服务访问本页，并确认数据文件完整。`;
    }
  }
  init();
})();
