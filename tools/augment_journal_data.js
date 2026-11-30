const fs = require('fs');
const outputDir = 'D:/Dev/Zenith0ra.github.io/assets/data/journal';
const file = `${outputDir}/transactions.json`;
const data = JSON.parse(fs.readFileSync(file, 'utf8'));
const columns = data.columns;
const row = (id, t, merchant, product, direction, amount, status, category, refunded = false) =>
  [id, t, merchant, product, direction, amount, '支付宝', status, '支付宝', category, refunded];

const alipay = [
  row('ali-2026103023001419651401515572','2026-10-30 10:19:25','杭州深度求索','DeepSeek-API服务','expense',18.50,'交易成功','数字服务'),
  row('ali-2026110223001419651418139961','2026-11-02 07:22:10','鹰角网络','月卡','expense',30,'交易成功','游戏消费'),
  row('ali-2026110223001419651417418709','2026-11-02 07:22:30','鹰角网络','月卡','expense',30,'交易成功','游戏消费'),
  row('ali-2026110323001419651424460064','2026-11-03 11:30:12','起点读书','起点读书会员','expense',19,'交易成功','会员服务'),
  row('ali-2026110623001119651447032905','2026-11-06 15:51:05','明日**店','【预售】盲盒亚克力挂件-通行认证56.0 明日方舟 官方正版 等多件','expense',16.20,'交易关闭','游戏消费',true),
  row('ali-2026111123001319651420608155','2026-11-11 20:01:49','Sapphire Entertainment (HK) Co., Limited','小黑盒-商品购买','expense',38.08,'交易成功','游戏消费'),
  row('ali-2026111123001319651420983338','2026-11-11 20:03:47','Sapphire Entertainment (HK) Co., Limited','小黑盒-商品购买','expense',10.45,'交易成功','游戏消费'),
  row('ali-2026111123001319651421767201','2026-11-11 20:04:42','Sapphire Entertainment (HK) Co., Limited','小黑盒-商品购买','expense',10.45,'交易成功','游戏消费'),
  row('ali-2026111123001319651420416503','2026-11-11 20:05:16','Sapphire Entertainment (HK) Co., Limited','小黑盒-商品购买','expense',10.15,'交易成功','游戏消费'),
  row('ali-2026111323001119651435647552','2026-11-13 09:10:48','淘宝商家 x***7','明日方舟通行证54.0','expense',55,'交易成功','游戏消费'),
  row('ali-2026111323001419651433082844','2026-11-13 09:21:50','高德打车','高德打车订单','expense',26.82,'交易成功','交通'),
  row('ali-2026111323001419651433205501','2026-11-13 11:33:22','高德打车','高德打车订单','expense',14.81,'交易成功','交通'),
  row('ali-2026111423001419651440288950','2026-11-14 10:05:37','高德打车','高德打车订单','expense',13.48,'交易成功','交通'),
  row('ali-2026111423001419651442137602','2026-11-14 13:56:27','鹰角网络','维维美的照片集','expense',6,'交易成功','游戏消费'),
  row('ali-2026110623001119651447032905_5127403863157016028','2026-11-15 11:56:06','明日**店','退款-【预售】盲盒亚克力挂件-通行认证56.0 明日方舟 官方正版 等多件','refund',16.20,'退款成功','退款'),
  row('ali-2026111723001119651459013447','2026-11-17 10:59:43','淘宝商家 x***9','日语红蓝宝N1-N5电子版','expense',0.99,'交易成功','学习'),
  row('ali-2026111723001119651459366241','2026-11-17 11:03:21','淘宝商家 x***4','百度网盘极速下载1天卡','expense',1.10,'交易成功','数字服务'),
  row('ali-2026111923001119651409867812','2026-11-19 12:27:49','淘宝闪购','汉堡王(五道口19195店)外卖订单','expense',19.80,'交易成功','餐饮'),
  row('ali-2026111923001119651411628414','2026-11-19 17:02:49','淘宝商家 t***9','第4阶段3x3任务s12赛季','expense',49.99,'交易成功','游戏消费'),
  row('ali-2026111923001119651409694222','2026-11-19 17:09:37','淘宝闪购','达美乐比萨五道口店外卖订单','expense',40.60,'交易成功','餐饮'),
  row('ali-2026111923001119651407008978','2026-11-19 17:09:37','淘宝闪购','超级吃货卡','expense',0.90,'交易成功','餐饮'),
  row('ali-2026112023001119651411622469','2026-11-20 00:07:20','淘宝商家 x***5','日语学习资料（标日）','expense',0.01,'交易成功','学习'),
  row('ali-20261120200040011100650068257406','2026-11-20 11:16:04','中国银行','提现-实时提现','transfer',0.62,'交易成功','内部划转'),
  row('ali-2026112423001119651438753258','2026-11-24 16:16:49','淘宝商家 x***0','飞猫盘会员超级VIP下载','expense',1,'等待确认收货','数字服务'),
  row('ali-2026112423001119651442168758','2026-11-24 18:16:37','淘宝商家 t***8','百度网盘极速下载1天卡','expense',0.96,'等待确认收货','数字服务'),
  row('ali-2026112523001119651448166275','2026-11-25 14:40:54','淘宝商家 富***络','百度网盘一天卡超级会员SVIP日卡','expense',1.68,'等待确认收货','数字服务'),
  row('ali-2026112523001419651447583977','2026-11-25 15:11:56','百度网盘','百度网盘超级会员(1个月-自动续费)','expense',24.82,'交易成功','数字服务'),
  row('ali-2026112823001419651407233034','2026-11-28 13:28:57','大粒子','订单17692888','expense',9.90,'交易成功','数字服务'),
  row('ali-2026113023001319651419779873','2026-11-30 13:46:39','Sapphire Entertainment (HK) Co., Limited','小黑盒-商品购买','expense',148.05,'交易成功','游戏消费')
];

const existing = new Set(data.rows.map(item => item[0]));
data.rows.push(...alipay.filter(item => !existing.has(item[0])));
data.rows.sort((a, b) => a[1].localeCompare(b[1]) || a[0].localeCompare(b[0]));
fs.writeFileSync(file, JSON.stringify(data, null, 2) + '\n');

const supplements = [
  {id:'supplement-arknights-pass-20261113',t:'2026-11-13 09:10',company:'鹰角网络',game:'明日方舟',genre:'策略塔防',kind:'游戏周边',product:'明日方舟通行证54.0',amount:55,platform:'第三方周边',source:'支付宝',pay:'支付宝',confidence:'高'},
  {id:'supplement-dimensiongo-20261114',t:'2026-11-14 11:21',company:'次元GO',game:'未归属游戏周边',genre:'其他',kind:'游戏周边',product:'次元GO（具体商品未记录）',amount:90,platform:'线下商店',source:'微信',pay:'零钱通',confidence:'待确认'},
  {id:'supplement-blg-20261119',t:'2026-11-19 11:17',company:'哔哩哔哩',game:'英雄联盟赛事收藏',genre:'电竞收藏',kind:'数字收藏集',product:'BLG2026LPL出征收藏集',amount:4.9,platform:'哔哩哔哩',source:'微信',pay:'零钱通',confidence:'高'},
  {id:'supplement-delta-service-20261119',t:'2026-11-19 17:02',company:'腾讯游戏',game:'三角洲行动',genre:'战术射击',kind:'游戏服务',product:'第4阶段3x3任务s12赛季',amount:49.99,platform:'第三方服务',source:'支付宝',pay:'支付宝',confidence:'中'},
  {id:'supplement-endfield-pass-20261125',t:'2026-11-25 11:18',company:'鹰角网络',game:'明日方舟：终末地',genre:'即时策略 RPG',kind:'通行证',product:'协议通行证·协议定制',amount:68,platform:'官方充值',source:'微信',pay:'零钱通',confidence:'高'},
  {id:'supplement-steam-20261130',t:'2026-11-30 13:46',company:'未标注厂商',game:'未归属 Steam 购买',genre:'其他',kind:'Steam 消费（待确认）',product:'Steampowered.com（具体商品未记录）',amount:93.6,platform:'Steam',source:'微信',pay:'零钱通',confidence:'待确认'},
  {id:'supplement-xiaoheihe-20261130',t:'2026-11-30 13:46',company:'小黑盒',game:'未归属游戏商品',genre:'其他',kind:'游戏商品（待确认）',product:'小黑盒-商品购买',amount:148.05,platform:'小黑盒',source:'支付宝',pay:'支付宝',confidence:'待确认'}
];
fs.writeFileSync(`${outputDir}/game-supplement.json`, JSON.stringify(supplements, null, 2) + '\n');
console.log(`Ledger rows: ${data.rows.length}; game supplements: ${supplements.length}`);
