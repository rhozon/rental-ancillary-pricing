/* Interactive part of the rental add-on pricing case. Plain JavaScript + Chart.js, from data.json
   (python -m scripts.export_app). Calculations that run live are in core.js. All data are synthetic. */
(function () {
  'use strict';
  var root = document.getElementById('rap-app');
  if (!root || !window.RAP) return;
  var R = window.RAP;
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0;
  var LOC = PT ? 'pt-BR' : 'en-US';
  var C = { truth: '#475569', a: '#1d4ed8', b: '#c2410c', c: '#0f766e', d: '#7c3aed', e: '#b45309', band: 'rgba(194,65,12,.10)' };
  var ADDONS = ['ldw', 'sli', 'fuel', 'rsa'];

  var T = PT ? {
    loading: 'Carregando...', failed: 'Não foi possível carregar os dados. Recarregue a página para tentar de novo.',
    synthetic: 'Dados sintéticos: gerados por um processo com parâmetros conhecidos, calibrado em séries públicas agregadas. Nenhum dado de empresa. A "verdade" de cada tabela é o parâmetro do gerador.',
    tabs: ['Preço que nunca mudou', 'Poucos dados', 'Dados faltantes', 'Bootstrap e universo', 'Laboratório de preço', 'Experimento', 'Segmentos e choques'],
    addon: 'Adicional', an: { ldw: 'Proteção do carro', sli: 'Proteção de terceiros', fuel: 'Plano de combustível', rsa: 'Assistência na estrada', seat: 'Cadeirinha' },
    method: 'Método', est: 'Estimativa', se: 'Erro padrão', truth: 'Verdade', gap: 'Erro',
    m51: { 'Naive regression on history': 'Regressão simples no histórico', 'Discontinuity at utilisation steps': 'Descontinuidade nos degraus de ocupação', 'Discontinuity, with customer controls': 'Descontinuidade, com controles do cliente',
      'Instrument: rental price index': 'Instrumento: índice de preço de aluguel', 'Instrument: rental price index, without spring 2024': 'Mesmo instrumento, sem a primavera de 2024',
      "Instrument: other stores' rates in the region": 'Instrumento: diária das outras lojas da região', 'A/B test': 'Teste A/B', 'A/B test with CUPED': 'Teste A/B com CUPED',
      'A/B test with covariates': 'Teste A/B com covariáveis' },
    c51: ['Ofertas antes do teste', 'Preços distintos da proteção do carro', 'Razão proteção/diária (p10 a p90)'],
    c51s: ['só reservas, jan/2023 a jun/2025', 'um por loja e classe', 'a diária muda, o preço não'],
    t51: 'Elasticidade da adesão ao próprio preço, por método', t51b: 'Adesão por faixa da razão preço do adicional / diária (antes do teste)',
    ax51: 'Razão (preço / diária)', axTake: 'Adesão', axEl: 'Elasticidade',
    say51: 'A regressão simples erra porque dias cheios sobem a diária e trazem clientes mais dispostos a comprar. A descontinuidade nos degraus e o teste A/B usam variação que não depende do cliente.',
    say51abs: 'Para assistência na estrada a curva por razão não se aplica: a adesão depende do preço em dólares, não da razão com a diária.',
    nc: 'Controle negativo: adesão contra o log da diária, com o preço do adicional parado. Vale na assistência, cobrada em dólar: a diária não entra no preço dela, então a inclinação é só demanda. Nas proteções a diária faz parte do preço, e parte da inclinação é efeito do preço.', ncH: ['Adicional', 'Coeficiente', 'Erro padrão'],
    store: 'Loja', size: { small: 'pequena', medium: 'média', large: 'grande' }, kind: { airport: 'aeroporto', downtown: 'bairro' },
    c52: ['Reservas da loja no teste', 'Estimativa só com a loja', 'Estimativa com partilha', 'Verdade da loja', 'Meses de teste para separar esta loja'],
    t52: 'Estimativa por loja contra a verdade (60 lojas)', l52: ['Só com a loja', 'Com partilha', 'Verdade = estimativa'],
    ax52x: 'Elasticidade verdadeira da loja', ax52y: 'Estimada',
    h52: ['Abordagem', 'Lojas pequenas', 'Médias', 'Grandes', 'Todas'], t52b: 'Erro médio (raiz do erro quadrático) por tamanho de loja',
    m52: { 'no pooling': 'Cada loja sozinha', 'complete pooling': 'Um número para todas', 'partial pooling (region)': 'Partilha por região',
      'partial pooling (kind and size)': 'Partilha por tipo e tamanho', 'prior -0.5, sd 0.1': 'Prior -0,5 (dp 0,1)', 'prior -1.5, sd 0.1': 'Prior -1,5 (dp 0,1)', 'prior -0.7, sd 0.3': 'Prior -0,7 (dp 0,3)' },
    t52c: 'Modelos de adesão: menos parâmetros contra mais variáveis (fora do tempo)', h52c: ['Modelo', 'Perda log', 'Perda log, lojas pequenas', 'Elasticidade implícita', 'Parâmetros'],
    mm: { 'logit, few variables': 'Logit com poucas variáveis', 'logit + store rate, raw': 'Logit + taxa da loja, crua', 'logit + store rate, shrunk': 'Logit + taxa da loja, encolhida', 'gradient boosting, all variables': 'Gradient boosting, todas as variáveis' },
    say52: 'O erro padrão de uma loja (mediana {se}) é muito maior que a diferença real entre lojas ({sd}). Com este teste, preço por loja seria ruído; partilhar entre lojas corta o erro.',
    c53: ['Desistência nos meses com registro completo', 'Índice de preço: quem reservou / quem desistiu', 'Inclinação da desistência no índice', 'Limites só com a hipótese de estabilidade'],
    t53: 'Desistência antes do registro completo', h53: ['Método', 'Estimativa', 'Erro padrão', 'Verdade'],
    m53: { 'Ignore the gap (bookings are all offers)': 'Ignorar a falta (reservas são todas as ofertas)', "Carry over the logged months' rate": 'Repetir a taxa dos meses registrados',
      'Weighting by the abandonment model, multiple imputation': 'Ponderar pela curva de desistência, imputação múltipla' },
    t53b: 'Adicionais vendidos por oferta antes do registro completo', h53b: ['Adicional', 'Ignorando a falta', 'Ponderado', 'Verdade'],
    t53c: 'No teste: só adesão contra por oferta (com reservas perdidas)', h53c: ['Adicional', 'Só adesão', 'Verdade', 'Por oferta', 'Verdade', 'Reservas'],
    t53d: 'Limites de Lee, como se só as reservas tivessem sido registradas (preço alto contra controle)', h53d: ['Adicional', 'Limite inferior', 'Superior', 'Diferença simples', 'Verdade', 'Parte aparada'],
    months: 'Meses de registro completo', t53e: 'Quanto cada mês de registro aperta a curva de desistência',
    c53m: ['Inclinação estimada', 'Desistência reconstruída antes do registro'], ax53: 'Erro padrão da inclinação',
    say53: 'Quem desistiu viu adicionais mais caros: a falta não é ao acaso. Dado o preço, ela é explicável, por isso a ponderação funciona. Se a desistência dependesse de algo não registrado, só limites seriam honestos.',
    c54: ['Erro padrão, sorteando ofertas', 'Sorteando loja e semana', 'Sorteando lojas inteiras'], c54s: 'adesão à proteção antes do teste',
    t54: 'Cobertura dos intervalos de 95% em {n} mundos refeitos', h54: ['Sorteio', 'Cobre o próprio mundo', 'Cobre o processo (loja nova, ano novo)', 'Erro padrão médio', 'Desvio real da estimativa'],
    stat: 'Estatística', st: { take_rate: 'Taxa de adesão', ab_elasticity: 'Elasticidade do A/B' }, cl: { offer: 'oferta a oferta', 'store-week': 'loja e semana', store: 'loja inteira' },
    t54b: 'Elasticidade da proteção: amostra contra universo', u: ['Verdade na amostra', 'Verdade no universo', 'Como amostrado', 'Reponderado', 'MRP'],
    say54u: 'Amostra: {a}% das ofertas em aeroporto. Universo suposto: {b}%. A reponderação não chega na verdade do universo: o bairro tem poucas ofertas para medir a resposta dele.',
    t54c: 'Adesão prevista fora da faixa testada', ax54: 'Preço / preço histórico', mo: { truth: 'Verdade', 'Linear in log price': 'Reta no log do preço', 'Quadratic in log price': 'Quadrática', Boosting: 'Gradient boosting', 'Logit in log price': 'Logit no log do preço' },
    say54o: 'O teste variou o preço de 0,90 a 1,10. Além disso, a forma do modelo decide: o gradient boosting fica parado no último preço testado e a quadrática despenca.',
    factor: 'Preço da proteção (1,00 = atual)', c55: ['Lucro por oferta, estimado', 'Lucro por oferta, verdade', 'Reservas por oferta', 'Receita do adicional', 'Custo de sinistro coberto'],
    t55: 'Lucro por oferta conforme o preço da proteção', l55: ['Estimado', 'Verdade'], ax55: 'US$ por oferta',
    t55b: 'Três políticas e o ótimo verdadeiro', h55: ['Política', 'Preço', 'Lucro estimado', 'Lucro verdadeiro', 'Reservas', 'Receita do adicional', 'Sinistro', 'Passos de 10%'],
    pol: { 'Fixed price': 'Preço atual', 'Add-on revenue rule': 'Regra de receita do adicional', 'Estimated profit optimum': 'Ótimo estimado', 'Oracle optimum': 'Ótimo verdadeiro (só para comparar)' },
    t55c: 'Custo esperado de sinistro por aluguel, por classe', h55c: ['Classe', 'Estimado', 'Verdade', 'Severidade estimada', 'Verdadeira', 'Proteção por dia'],
    cls: { economy: 'econômico', compact: 'compacto', midsize: 'médio', suv: 'SUV', luxury: 'luxo' },
    say55: 'Lucro por oferta = margem da diária + adicionais - sinistros cobertos, tudo vezes a chance de não desistir. Hipóteses: margem da diária de 30%, preço entre 0,80 e 1,30.',
    perDay: 'Reservas por dia no teste', mde: 'Menor efeito a detectar (elasticidade)', cuped: 'CUPED ligado',
    c56: ['Dias, A/B por usuário', 'Dias, switchback por loja e semana', 'Efeito de desenho do switchback', 'Variância removida pelo CUPED'],
    t56: 'Dias até concluir conforme o efeito procurado', l56: ['A/B por usuário', 'Switchback'], ax56: 'Dias',
    say56: 'Preço de adicional pode ser sorteado por cliente: não consome frota. Teste da diária mexe na frota compartilhada e pede switchback por loja e semana, que custa mais dias.',
    t57: 'Preço por grupo de viajante, escolhido em jul-set e avaliado em out-dez de 2025', h57: ['Política', 'Valor ponderado', 'Erro padrão', 'Verdade'],
    grp: { long: 'antecedência longa', short_or_corp: 'em cima da hora ou corporativo' },
    t57b: 'Auditoria: o grupo não vira proxy de local', h57b: ['Tipo de loja', 'Parte em cima da hora ou corporativa', 'Preço médio implícito'],
    t57c: 'Previsão da adesão semanal (erro absoluto ponderado, 2025)', ax57: 'Semanas à frente',
    fm: { 'Last 8 weeks': 'Últimas 8 semanas', 'Last year, rescaled': 'Ano anterior reescalado', 'Boosting with bookings on hand': 'Boosting com reservas já feitas' },
    thr: 'Alarme quando o ritmo passa de', run: 'Dias seguidos', t57d: 'Reservas na mão 14 dias antes da retirada, contra o esperado',
    c57: ['Primeiro alarme no choque', 'Antecedência sobre o início', 'Alarmes falsos em 2 anos', 'Erro da previsão só com histórico'],
    none: 'nenhum', daysBefore: '{d} dias antes', ratioAx: 'Ritmo / esperado', surge: 'choque de demanda (não anunciado)',
    say57: 'Erro da previsão só com o ano anterior: {a}% no choque, {b}% um ano depois (esperava o choque de novo), {c}% nos outros dias.',
    dayU: 'dias'
  } : {
    loading: 'Loading...', failed: 'Could not load the data. Reload the page to try again.',
    synthetic: 'Synthetic data: generated by a process with known parameters, calibrated on aggregate public series. No company data. The "truth" in each table is the generator\'s parameter.',
    tabs: ['Prices that never moved', 'Thin data', 'Missing data', 'Bootstrap and universe', 'Price lab', 'Experiment', 'Segments and surges'],
    addon: 'Add-on', an: { ldw: 'Damage waiver', sli: 'Liability cover', fuel: 'Fuel plan', rsa: 'Roadside assistance', seat: 'Child seat' },
    method: 'Method', est: 'Estimate', se: 'Std. error', truth: 'Truth', gap: 'Error',
    m51: {}, c51: ['Offers before the test', 'Distinct damage-waiver prices', 'Waiver / base rate ratio (p10 to p90)'],
    c51s: ['bookings only, Jan 2023 to Jun 2025', 'one per store and class', 'the rate moves, the price does not'],
    t51: 'Elasticity of take with respect to its own price, by method', t51b: 'Take rate by band of add-on price / base rate (before the test)',
    ax51: 'Ratio (price / base rate)', axTake: 'Take rate', axEl: 'Elasticity',
    say51: 'The naive regression goes wrong because busy days raise the rate and bring customers keener to buy. The discontinuity at the steps and the A/B test use variation that does not depend on the customer.',
    say51abs: 'For roadside assistance the ratio curve does not apply: take depends on the dollar price, not on its ratio to the rate.',
    nc: 'Negative control: take on the log base rate, with the add-on price fixed. It is valid for roadside assistance, priced in dollars: the rate is not in its price, so the slope is demand alone. For the protections the rate is part of the price, and part of the slope is the price effect.', ncH: ['Add-on', 'Coefficient', 'Std. error'],
    store: 'Store', size: { small: 'small', medium: 'medium', large: 'large' }, kind: { airport: 'airport', downtown: 'downtown' },
    c52: ['Store bookings in the test', 'Estimate from the store alone', 'Estimate with pooling', 'Store truth', 'Months of testing to tell this store apart'],
    t52: 'Store estimates against the truth (60 stores)', l52: ['Store alone', 'Pooled', 'Truth = estimate'],
    ax52x: 'True store elasticity', ax52y: 'Estimated',
    h52: ['Approach', 'Small stores', 'Medium', 'Large', 'All'], t52b: 'Root mean squared error by store size',
    m52: { 'no pooling': 'Each store alone', 'complete pooling': 'One number for all', 'partial pooling (region)': 'Pooling by region',
      'partial pooling (kind and size)': 'Pooling by kind and size', 'prior -0.5, sd 0.1': 'Prior -0.5 (sd 0.1)', 'prior -1.5, sd 0.1': 'Prior -1.5 (sd 0.1)', 'prior -0.7, sd 0.3': 'Prior -0.7 (sd 0.3)' },
    t52c: 'Take models: fewer parameters against more variables (out of time)', h52c: ['Model', 'Log loss', 'Log loss, small stores', 'Implied elasticity', 'Parameters'],
    mm: { 'logit, few variables': 'Logit, few variables', 'logit + store rate, raw': 'Logit + store rate, raw', 'logit + store rate, shrunk': 'Logit + store rate, shrunk', 'gradient boosting, all variables': 'Gradient boosting, all variables' },
    say52: 'A store\'s standard error (median {se}) is far larger than the real difference between stores ({sd}). With this test a store-level price would be noise; pooling across stores cuts the error.',
    c53: ['Abandonment in the fully logged months', 'Price index: booked / abandoned', 'Abandonment slope on the index', 'Bounds from stability alone'],
    t53: 'Abandonment before full logging', h53: ['Method', 'Estimate', 'Std. error', 'Truth'], m53: {},
    t53b: 'Add-ons sold per offer before full logging', h53b: ['Add-on', 'Ignoring the gap', 'Weighted', 'Truth'],
    t53c: 'In the test: take only against per offer (with lost bookings)', h53c: ['Add-on', 'Take only', 'Truth', 'Per offer', 'Truth', 'Bookings'],
    t53d: 'Lee bounds, as if only bookings had been logged (high price against control)', h53d: ['Add-on', 'Lower bound', 'Upper', 'Plain difference', 'Truth', 'Share trimmed'],
    months: 'Months of full logging', t53e: 'How each month of logging tightens the abandonment curve',
    c53m: ['Estimated slope', 'Rebuilt abandonment before logging'], ax53: 'Std. error of the slope',
    say53: 'Customers who abandoned saw dearer add-ons: the gap is not random. Given the price it is explainable, which is why weighting works. Had abandonment depended on something unlogged, only bounds would be honest.',
    c54: ['Std. error, resampling offers', 'Resampling store-weeks', 'Resampling whole stores'], c54s: 'damage-waiver take before the test',
    t54: 'Coverage of 95% intervals over {n} redrawn worlds', h54: ['Resampling', 'Covers its own world', 'Covers the process (new store, new year)', 'Mean std. error', 'Actual spread of the estimate'],
    stat: 'Statistic', st: { take_rate: 'Take rate', ab_elasticity: 'A/B elasticity' }, cl: { offer: 'offer by offer', 'store-week': 'store and week', store: 'whole store' },
    t54b: 'Damage-waiver elasticity: sample against universe', u: ['Truth in the sample', 'Truth in the universe', 'As sampled', 'Raked', 'MRP'],
    say54u: 'Sample: {a}% of offers at airports. Assumed universe: {b}%. Reweighting does not reach the universe truth: downtown has too few offers to measure its own response.',
    t54c: 'Predicted take outside the tested range', ax54: 'Price / historical price', mo: { truth: 'Truth', 'Linear in log price': 'Straight line in log price', 'Quadratic in log price': 'Quadratic', Boosting: 'Gradient boosting', 'Logit in log price': 'Logit in log price' },
    say54o: 'The test moved the price from 0.90 to 1.10. Beyond that, the model\'s shape decides: boosting stays flat at the last tested price and the quadratic plunges.',
    factor: 'Waiver price (1.00 = today)', c55: ['Profit per offer, estimated', 'Profit per offer, truth', 'Bookings per offer', 'Add-on revenue', 'Covered claim cost'],
    t55: 'Profit per offer as the waiver price changes', l55: ['Estimated', 'Truth'], ax55: 'US$ per offer',
    t55b: 'Three policies and the true optimum', h55: ['Policy', 'Price', 'Estimated profit', 'True profit', 'Bookings', 'Add-on revenue', 'Claims', '10% steps'],
    pol: { 'Fixed price': 'Today\'s price', 'Add-on revenue rule': 'Add-on revenue rule', 'Estimated profit optimum': 'Estimated optimum', 'Oracle optimum': 'True optimum (for comparison only)' },
    t55c: 'Expected claim cost per rental, by class', h55c: ['Class', 'Estimated', 'Truth', 'Estimated severity', 'True', 'Waiver per day'],
    cls: { economy: 'economy', compact: 'compact', midsize: 'midsize', suv: 'SUV', luxury: 'luxury' },
    say55: 'Profit per offer = base-rate margin + add-ons - covered claims, all times the chance of not abandoning. Assumptions: 30% base-rate margin, price between 0.80 and 1.30.',
    perDay: 'Bookings per day in the test', mde: 'Smallest effect to detect (elasticity)', cuped: 'CUPED on',
    c56: ['Days, user-level A/B', 'Days, store-week switchback', 'Switchback design effect', 'Variance removed by CUPED'],
    t56: 'Days to conclude by the effect sought', l56: ['User-level A/B', 'Switchback'], ax56: 'Days',
    say56: 'An add-on price can be randomised per customer: it does not use fleet. A test of the base rate moves a shared fleet and needs a switchback by store and week, which costs more days.',
    t57: 'Price per traveller group, chosen in Jul-Sep and judged in Oct-Dec 2025', h57: ['Policy', 'Weighted value', 'Std. error', 'Truth'],
    grp: { long: 'long lead time', short_or_corp: 'short lead or corporate' },
    t57b: 'Audit: the group does not turn into a proxy for place', h57b: ['Store kind', 'Share short lead or corporate', 'Mean implied price'],
    t57c: 'Weekly take-rate forecast (weighted absolute error, 2025)', ax57: 'Weeks ahead',
    fm: { 'Last 8 weeks': 'Last 8 weeks', 'Last year, rescaled': 'Last year, rescaled', 'Boosting with bookings on hand': 'Boosting with bookings on hand' },
    thr: 'Alarm when pace exceeds', run: 'Days in a row', t57d: 'Bookings on hand 14 days before pickup, against expected',
    c57: ['First alarm in the surge', 'Lead over its start', 'False alarms in 2 years', 'Error of the history-only forecast'],
    none: 'none', daysBefore: '{d} days before', ratioAx: 'Pace / expected', surge: 'demand surge (unannounced)',
    say57: 'Error of the forecast from last year alone: {a}% in the surge, {b}% a year later (it expected the surge again), {c}% on other days.',
    dayU: 'days'
  };

  function lab(map, k) { return (map && map[k]) || k; }
  function nf(x, d) { return x === null || x === undefined || !isFinite(x) ? '–' : Number(x).toLocaleString(LOC, { minimumFractionDigits: d, maximumFractionDigits: d }); }
  function pct(x, d) { return nf(100 * x, d === undefined ? 1 : d) + '%'; }
  function usd(x) { return 'US$ ' + nf(x, 2); }
  function fill(s, o) { return s.replace(/\{(\w+)\}/g, function (_, k) { return o[k]; }); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; }
  function cards(list) {
    var w = el('div', 'rap-cards');
    list.forEach(function (c) { w.appendChild(el('div', 'rap-card', '<div class="rap-card-l">' + c[0] + '</div><div class="rap-card-v">' + c[1] + '</div>' + (c[2] ? '<div class="rap-card-s">' + c[2] + '</div>' : ''))); });
    return w;
  }
  function table(head, rows, sel) {
    var h = '<thead><tr>' + head.map(function (x) { return '<th>' + x + '</th>'; }).join('') + '</tr></thead><tbody>';
    rows.forEach(function (r, i) { h += '<tr' + (sel === i ? ' class="sel"' : '') + '>' + r.map(function (x) { return '<td>' + x + '</td>'; }).join('') + '</tr>'; });
    return el('table', 'rap-table', h + '</tbody>');
  }
  function h4(s) { return el('h4', null, s); }
  function say(s) { return el('p', 'rap-say', s); }
  function select(label, opts, val, on) {
    var w = el('label', 'rap-ctl', '<span>' + label + '</span>'), s = el('select');
    opts.forEach(function (o) { var op = el('option', null, o[1]); op.value = o[0]; if (String(o[0]) === String(val)) op.selected = true; s.appendChild(op); });
    s.addEventListener('change', function () { on(s.value); });
    w.appendChild(s); return w;
  }
  function slider(label, min, max, step, val, fmt, on) {
    var w = el('label', 'rap-ctl'), sp = el('span', null, label + ': ' + fmt(val)), i = el('input');
    i.type = 'range'; i.min = min; i.max = max; i.step = step; i.value = val;
    i.addEventListener('input', function () { sp.textContent = label + ': ' + fmt(+i.value); on(+i.value); });
    w.appendChild(sp); w.appendChild(i); return w;
  }
  var charts = [];
  function chart(parent, cfg) {
    var box = el('div', 'rap-chart'), cv = el('canvas');
    box.appendChild(cv); parent.appendChild(box);
    cfg.options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { labels: { boxWidth: 12, font: { size: 11 } } } } }, cfg.options || {});
    var c = new Chart(cv, cfg); charts.push(c); return c;
  }
  function axes(x, y, extra) {
    return Object.assign({ x: { type: 'linear', title: { display: true, text: x } }, y: { title: { display: true, text: y } } }, extra || {});
  }

  if (window.Chart) Chart.defaults.locale = LOC;
  var D, body, tabBar, current = 0;

  function tab51(p) {
    var d = D.s51, dg = d.diagnosis, state = { a: 'ldw' };
    p.appendChild(cards([[T.c51[0], nf(dg.offers_pre, 0), T.c51s[0]], [T.c51[1], nf(dg.cells_with_one_ldw_price, 0), T.c51s[1]],
      [T.c51[2], nf(dg.ratio_p10_p50_p90[0], 2) + ' – ' + nf(dg.ratio_p10_p50_p90[2], 2), T.c51s[2]]]));
    var ctl = el('div', 'rap-ctls'), out = el('div');
    ctl.appendChild(select(T.addon, ADDONS.map(function (a) { return [a, T.an[a]]; }), state.a, function (v) { state.a = v; draw(); }));
    p.appendChild(ctl); p.appendChild(out);
    function draw() {
      out.innerHTML = '';
      var rows = d.scoreboard.filter(function (r) { return r.addon === state.a; });
      out.appendChild(h4(T.t51));
      out.appendChild(table([T.method, T.est, T.se, T.truth, T.gap], rows.map(function (r) {
        return [lab(T.m51, r.method), nf(r.estimate, 2), nf(r.se, 2), nf(r.truth, 2), nf(r.estimate - r.truth, 2)];
      })));
      chart(out, { type: 'bar', data: { labels: rows.map(function (r) { return lab(T.m51, r.method); }), datasets: [
        { label: T.est, data: rows.map(function (r) { return r.estimate; }), backgroundColor: C.a },
        { label: T.truth, data: rows.map(function (r) { return r.truth; }), backgroundColor: C.truth }] },
        options: { indexAxis: 'y', scales: { x: { title: { display: true, text: T.axEl } }, y: { ticks: { font: { size: 10 } } } } } });
      out.appendChild(say(state.a === 'rsa' ? T.say51abs : T.say51));
      var bins = d.ratio_bins[state.a === 'rsa' ? 'rsa' : 'ldw'];
      out.appendChild(h4(T.t51b + ' · ' + T.an[state.a === 'rsa' ? 'rsa' : 'ldw']));
      chart(out, { type: 'line', data: { datasets: [{ label: T.axTake, data: bins.map(function (b) { return { x: b.x, y: b.take }; }), borderColor: C.a, backgroundColor: C.a, pointRadius: 4 }] },
        options: { scales: axes(state.a === 'rsa' ? 'US$' : T.ax51, T.axTake) } });
      out.appendChild(h4(T.nc));
      out.appendChild(table(T.ncH, d.negative_control.map(function (r) { return [T.an[r.addon], nf(r.coef, 2), nf(r.se, 3)]; })));
    }
    draw();
  }

  function tab52(p) {
    var d = D.s52, stores = d.stores.slice().sort(function (a, b) { return a.volume - b.volume; }), state = { s: stores[0].store_id };
    var ctl = el('div', 'rap-ctls'), out = el('div');
    ctl.appendChild(select(T.store, stores.map(function (s) { return [s.store_id, s.store_id + ' · ' + T.kind[s.kind] + ' · ' + T.size[s.size] + ' · ' + nf(s.n, 0)]; }), state.s, function (v) { state.s = v; draw(); }));
    p.appendChild(ctl); p.appendChild(out);
    p.appendChild(say(fill(T.say52, { se: nf(d.diagnosis.store_se_median, 2), sd: nf(d.diagnosis.true_store_spread_sd, 2) })));
    var sb = {};
    d.scoreboard.forEach(function (r) { (sb[r.method] = sb[r.method] || {})[r.size] = r.rmse; });
    p.appendChild(h4(T.t52b));
    p.appendChild(table(T.h52, Object.keys(sb).map(function (m) { return [lab(T.m52, m), nf(sb[m].small, 2), nf(sb[m].medium, 2), nf(sb[m].large, 2), nf(sb[m].all, 2)]; })));
    p.appendChild(h4(T.t52c));
    p.appendChild(table(T.h52c, d.models.map(function (r) { return [lab(T.mm, r.model), nf(r.log_loss, 4), nf(r.log_loss_small, 4), nf(r.elasticity, 2), nf(r.parameters, 0)]; })));
    function draw() {
      out.innerHTML = '';
      var s = stores.filter(function (x) { return x.store_id === state.s; })[0];
      out.appendChild(cards([[T.c52[0], nf(s.n, 0)], [T.c52[1], nf(s.est, 2) + ' ± ' + nf(1.96 * s.se, 2)], [T.c52[2], nf(s.post, 2)], [T.c52[3], nf(s.truth, 2)],
        [T.c52[4], nf(s.months_for_se_at_spread, 0)]]));
      out.appendChild(h4(T.t52));
      var lo = -2.5, hi = 1.0;
      chart(out, { type: 'scatter', data: { datasets: [
        { label: T.l52[0], data: stores.map(function (x) { return { x: x.truth, y: Math.max(lo, Math.min(hi, x.est)) }; }), backgroundColor: 'rgba(194,65,12,.55)', pointRadius: stores.map(function (x) { return x.store_id === state.s ? 7 : 3; }) },
        { label: T.l52[1], data: stores.map(function (x) { return { x: x.truth, y: x.post }; }), backgroundColor: C.a, pointRadius: stores.map(function (x) { return x.store_id === state.s ? 7 : 3; }) },
        { label: T.l52[2], type: 'line', data: [{ x: -1.3, y: -1.3 }, { x: -0.2, y: -0.2 }], borderColor: C.truth, borderDash: [4, 4], pointRadius: 0 }] },
        options: { scales: axes(T.ax52x, T.ax52y, { y: { min: lo, max: hi, title: { display: true, text: T.ax52y } } }) } });
    }
    draw();
  }

  function tab53(p) {
    var d = D.s53, m = d.mechanism, f = d.abandon_model;
    p.appendChild(cards([[T.c53[0], pct(m.abandon_rate_full)], [T.c53[1], nf(m.q_booked, 3) + ' / ' + nf(m.q_abandoned, 3), 'z = ' + nf(m.mcar_z, 0)],
      [T.c53[2], nf(f.slope, 2) + ' (' + nf(f.se, 2) + ')', T.truth + ' ' + nf(f.truth, 1)],
      [T.c53[3], pct(d.bounds.stable_months[0]) + ' – ' + pct(d.bounds.stable_months[1])]]));
    p.appendChild(say(T.say53));
    p.appendChild(h4(T.t53));
    p.appendChild(table(T.h53, d.pre_rate.map(function (r) { return [lab(T.m53, r.method), pct(r.estimate, 2), r.se === null ? '–' : pct(r.se, 2), pct(r.truth, 2)]; })));
    p.appendChild(h4(T.t53b));
    p.appendChild(table(T.h53b, d.sold_per_offer.map(function (r) { return [T.an[r.addon], nf(r.ignore, 3), nf(r.weighted, 3), nf(r.truth, 3)]; })));
    p.appendChild(h4(T.t53c));
    p.appendChild(table(T.h53c, d.elasticity.map(function (r) { return [T.an[r.addon], nf(r.take_only, 2), nf(r.truth_take_only, 2), nf(r.per_offer, 2), nf(r.truth_per_offer, 2), nf(r.bookings, 2)]; })));
    p.appendChild(h4(T.t53d));
    p.appendChild(table(T.h53d, Object.keys(d.lee).map(function (a) { var b = d.lee[a]; return [T.an[a], nf(b.lo, 3), nf(b.hi, 3), nf(b.naive, 3), nf(b.truth_always_booked, 3), pct(b.trim_share)]; })));
    p.appendChild(h4(T.t53e));
    var lv = d.logging_value, ctl = el('div', 'rap-ctls'), out = el('div');
    ctl.appendChild(select(T.months, lv.map(function (r) { return [r.months, String(r.months)]; }), 4, draw));
    p.appendChild(ctl); p.appendChild(out);
    chart(p, { type: 'line', data: { datasets: [{ label: T.ax53, data: lv.map(function (r) { return { x: r.months, y: r.slope_se }; }), borderColor: C.a, backgroundColor: C.a }] },
      options: { scales: axes(T.months, T.ax53) } });
    function draw(k) {
      var r = lv.filter(function (x) { return String(x.months) === String(k); })[0];
      out.innerHTML = '';
      out.appendChild(cards([[T.c53m[0], nf(r.slope, 2) + ' ± ' + nf(1.96 * r.slope_se, 2), T.truth + ' ' + nf(f.truth, 1)],
        [T.c53m[1], pct(r.pre_rate, 2) + ' ± ' + pct(1.96 * r.pre_rate_se, 2), T.truth + ' ' + pct(d.pre_rate[0].truth, 2)]]));
    }
    draw(4);
  }

  function tab54(p) {
    var d = D.s54, bf = d.bootstrap_full_world;
    p.appendChild(cards([[T.c54[0], nf(bf.offer.se, 4), T.c54s], [T.c54[1], nf(bf['store-week'].se, 4)], [T.c54[2], nf(bf.store.se, 4)]]));
    if (d.coverage) {
      var ctl = el('div', 'rap-ctls'), out = el('div'), cov = d.coverage.table;
      ctl.appendChild(select(T.stat, ['take_rate', 'ab_elasticity'].map(function (s) { return [s, T.st[s]]; }), 'take_rate', draw));
      p.appendChild(h4(fill(T.t54, { n: d.coverage.reps }))); p.appendChild(ctl); p.appendChild(out);
      function draw(s) {
        out.innerHTML = '';
        out.appendChild(table(T.h54, ['offer', 'store-week', 'store'].map(function (c) {
          var r = cov.filter(function (x) { return x.stat === s && x.cluster === c; })[0];
          return [T.cl[c], pct(r.covers_world, 1), pct(r.covers_process, 1), nf(r.mean_se, 4), nf(r.sd_estimate, 4)];
        })));
      }
      draw('take_rate');
    }
    var u = d.universe;
    p.appendChild(h4(T.t54b));
    var vals = [u.truth_sample, u.truth_universe, u.plain.est, u.raked.est, u.mrp];
    chart(p, { type: 'bar', data: { labels: T.u, datasets: [{ label: T.axEl, data: vals, backgroundColor: [C.truth, C.truth, C.a, C.a, C.a] }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: T.axEl } } } } });
    p.appendChild(say(fill(T.say54u, { a: nf(100 * u.sample_mix.airport, 0), b: nf(100 * u.shares.airport, 0) })));
    var ctl2 = el('div', 'rap-ctls'), out2 = el('div');
    ctl2.appendChild(select(T.addon, ['ldw', 'rsa'].map(function (a) { return [a, T.an[a]]; }), 'ldw', drawO));
    p.appendChild(h4(T.t54c)); p.appendChild(ctl2); p.appendChild(out2);
    function drawO(a) {
      out2.innerHTML = '';
      var rows = d.out_of_range[a], keys = ['truth', 'Logit in log price', 'Linear in log price', 'Quadratic in log price', 'Boosting'], cols = [C.truth, C.a, C.c, C.d, C.b];
      chart(out2, { type: 'line', data: { datasets: keys.map(function (k, i) {
        return { label: lab(T.mo, k), data: rows.map(function (r) { return { x: r.factor, y: r[k] }; }), borderColor: cols[i], backgroundColor: cols[i], borderWidth: k === 'truth' ? 3 : 2, borderDash: k === 'truth' ? [] : [5, 3] };
      }) }, options: { scales: axes(T.ax54, T.axTake) } });
      out2.appendChild(say(T.say54o));
    }
    drawO('ldw');
  }

  function tab55(p) {
    var d = D.s6, curve = d.profit_curve, ctl = el('div', 'rap-ctls'), out = el('div');
    ctl.appendChild(slider(T.factor, 0.7, 1.6, 0.01, 1.0, function (v) { return nf(v, 2); }, draw));
    p.appendChild(ctl); p.appendChild(out);
    p.appendChild(say(T.say55));
    var holder = el('div'); p.appendChild(h4(T.t55)); p.appendChild(holder);
    var ch = chart(holder, { type: 'line', data: { datasets: [
      { label: T.l55[0], data: curve.map(function (r) { return { x: r.factor, y: r.est_profit }; }), borderColor: C.a, pointRadius: 0 },
      { label: T.l55[1], data: curve.map(function (r) { return { x: r.factor, y: r.true_profit }; }), borderColor: C.truth, pointRadius: 0, borderWidth: 3 },
      { label: T.factor, type: 'scatter', data: [], backgroundColor: C.b, pointRadius: 6 }] },
      options: { scales: axes(T.factor, T.ax55) } });
    p.appendChild(h4(T.t55b));
    p.appendChild(table(T.h55, d.policies.map(function (r) {
      return [lab(T.pol, r.policy), nf(r.factor, 2), usd(r.est_profit), usd(r.true_profit), pct(r.true_bookings), usd(r.true_addon_revenue), usd(r.true_claim_cost), nf(r.steps, 0)];
    })));
    p.appendChild(h4(T.t55c));
    p.appendChild(table(T.h55c, d.claims.by_class.map(function (r) {
      return [lab(T.cls, r.car_class), usd(r.est), usd(r.truth), usd(r.severity_est), usd(r.severity_truth), usd(r.ldw_per_day)];
    })));
    function draw(f) {
      out.innerHTML = '';
      out.appendChild(cards([[T.c55[0], usd(R.at(curve, f, 'est_profit'))], [T.c55[1], usd(R.at(curve, f, 'true_profit'))],
        [T.c55[2], pct(R.at(curve, f, 'true_book'))], [T.c55[3], usd(R.at(curve, f, 'true_addon_revenue'))], [T.c55[4], usd(R.at(curve, f, 'true_claim_cost'))]]));
      if (ch) { ch.data.datasets[2].data = [{ x: f, y: R.at(curve, f, 'true_profit') }]; ch.update(); }
    }
    draw(1.0);
  }

  function tab56(p) {
    var pw = D.s51.power, e = D.experiment, ref = { se: pw.se_plain, days: pw.days, perDay: e.offers_per_day, saved: pw.variance_saved };
    var st = { perDay: Math.round(e.offers_per_day), mde: 0.2, cuped: false };
    var ctl = el('div', 'rap-ctls'), out = el('div');
    var num = el('label', 'rap-ctl', '<span>' + T.perDay + '</span>'), ni = el('input');
    ni.type = 'number'; ni.min = 10; ni.step = 10; ni.value = st.perDay;
    ni.addEventListener('change', function () { st.perDay = Math.max(10, +ni.value || 10); draw(); });
    num.appendChild(ni); ctl.appendChild(num);
    ctl.appendChild(slider(T.mde, 0.05, 0.5, 0.01, st.mde, function (v) { return nf(v, 2); }, function (v) { st.mde = v; draw(); }));
    var cb = el('label', 'rap-ctl', '<span>' + T.cuped + '</span>'), ci = el('input'); ci.type = 'checkbox';
    ci.addEventListener('change', function () { st.cuped = ci.checked; draw(); }); cb.appendChild(ci); ctl.appendChild(cb);
    p.appendChild(ctl); p.appendChild(out); p.appendChild(say(T.say56));
    var holder = el('div'); p.appendChild(h4(T.t56)); p.appendChild(holder);
    function draw() {
      out.innerHTML = '';
      var dU = R.daysToConclude(ref, st.perDay, st.mde, st.cuped), dS = R.switchbackDays(ref, st.perDay, st.mde, e.store_week_icc, e.offers_per_store_week);
      var m = e.offers_per_store_week * st.perDay / ref.perDay;
      out.appendChild(cards([[T.c56[0], nf(Math.ceil(dU), 0) + ' ' + T.dayU], [T.c56[1], nf(Math.ceil(dS), 0) + ' ' + T.dayU],
        [T.c56[2], nf(R.designEffect(e.store_week_icc, m), 2)], [T.c56[3], pct(ref.saved)]]));
      holder.innerHTML = '';
      var xs = []; for (var x = 0.1; x <= 0.501; x += 0.02) xs.push(+x.toFixed(2));
      chart(holder, { type: 'line', data: { datasets: [
        { label: T.l56[0], data: xs.map(function (v) { return { x: v, y: R.daysToConclude(ref, st.perDay, v, st.cuped) }; }), borderColor: C.a, pointRadius: 0 },
        { label: T.l56[1], data: xs.map(function (v) { return { x: v, y: R.switchbackDays(ref, st.perDay, v, e.store_week_icc, e.offers_per_store_week) }; }), borderColor: C.b, pointRadius: 0 }] },
        options: { scales: axes(T.mde, T.ax56, { y: { type: 'logarithmic', title: { display: true, text: T.ax56 } } }) } });
    }
    draw();
  }

  function tab57(p) {
    var d = D.s6, ps = d.personalise;
    function polName(name) {
      if (!PT) return name.replace('short_or_corp', T.grp.short_or_corp).replace('long', T.grp.long);
      if (name === 'Fixed price') return 'Preço atual';
      if (name.indexOf('One price for all') === 0) return 'Um preço para todos (' + nf(ps.single, 2) + ')';
      return 'Um preço por grupo (' + Object.keys(ps.per_group).map(function (g) { return T.grp[g] + ' ' + nf(ps.per_group[g], 2); }).join(', ') + ')';
    }
    p.appendChild(h4(T.t57));
    p.appendChild(table(T.h57, ps.table.map(function (r) { return [polName(r.policy), usd(r.ipw_value), usd(r.ipw_se), usd(r.true_value)]; })));
    p.appendChild(h4(T.t57b));
    p.appendChild(table(T.h57b, ps.audit_kind.map(function (r) { return [T.kind[r.kind], pct(r.short_or_corp), nf(r.mean_factor, 3)]; })));
    p.appendChild(h4(T.t57c));
    var models = ['Last 8 weeks', 'Last year, rescaled', 'Boosting with bookings on hand'], cols = [C.c, C.d, C.a];
    chart(p, { type: 'line', data: { datasets: models.map(function (m, i) {
      return { label: lab(T.fm, m), data: d.forecast.filter(function (r) { return r.model === m && r.h; }).map(function (r) { return { x: r.h, y: 100 * r.wape }; }), borderColor: cols[i], backgroundColor: cols[i] };
    }) }, options: { scales: axes(T.ax57, '%') } });
    var pc = d.pace, st = { thr: 1.25, run: 3 }, ctl = el('div', 'rap-ctls'), out = el('div'), holder = el('div');
    ctl.appendChild(slider(T.thr, 1.05, 1.6, 0.01, st.thr, function (v) { return nf(v, 2); }, function (v) { st.thr = v; draw(); }));
    ctl.appendChild(slider(T.run, 1, 7, 1, st.run, function (v) { return nf(v, 0); }, function (v) { st.run = v; draw(); }));
    p.appendChild(h4(T.t57d)); p.appendChild(ctl); p.appendChild(out); p.appendChild(holder);
    p.appendChild(say(fill(T.say57, { a: nf(100 * pc.history_wape_shock, 0), b: nf(100 * pc.history_wape_echo_next_year, 0), c: nf(100 * pc.history_wape_other, 0) })));
    var shockEnd = '2024-05-26';
    var band = { id: 'rapBand', beforeDatasetsDraw: function (c) {
      var xs = c.scales.x, ys = c.scales.y, x0 = xs.getPixelForValue(Date.parse(pc.shock_start)), x1 = xs.getPixelForValue(Date.parse(shockEnd));
      c.ctx.save(); c.ctx.fillStyle = C.band; c.ctx.fillRect(x0, ys.top, x1 - x0, ys.bottom - ys.top); c.ctx.restore();
    } };
    function draw() {
      var al = R.alarms(pc.series, st.thr, st.run, pc.lead), sc = R.scoreAlarms(al, pc.shock_start, shockEnd);
      var lead = sc.first ? Math.round((Date.parse(pc.shock_start) - Date.parse(sc.first)) / 86400000) : null;
      out.innerHTML = '';
      out.appendChild(cards([[T.c57[0], sc.first ? new Date(sc.first + 'T00:00:00Z').toLocaleDateString(LOC, { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }) : T.none],
        [T.c57[1], lead === null ? '–' : fill(T.daysBefore, { d: lead })], [T.c57[2], nf(sc.falseAlarms, 0)],
        [T.c57[3], pct(pc.history_wape_shock, 0), T.surge]]));
      holder.innerHTML = '';
      chart(holder, { type: 'line', plugins: [band], data: { datasets: [
        { label: T.ratioAx, data: pc.series.map(function (r) { return { x: Date.parse(r.pickup_date), y: r.ratio }; }), borderColor: C.a, pointRadius: 0, borderWidth: 1 },
        { label: T.thr, data: [{ x: Date.parse(pc.series[0].pickup_date), y: st.thr }, { x: Date.parse(pc.series[pc.series.length - 1].pickup_date), y: st.thr }], borderColor: C.b, borderDash: [5, 4], pointRadius: 0 },
        { label: T.c57[0], type: 'scatter', data: al.map(function (a) { return { x: Date.parse(a.pickup_date), y: a.ratio }; }), backgroundColor: C.b, pointRadius: 4 }] },
        options: { scales: { x: { type: 'linear', ticks: { callback: function (v) { return new Date(v).toLocaleDateString(LOC, { month: 'short', year: '2-digit', timeZone: 'UTC' }); } } },
          y: { title: { display: true, text: T.ratioAx } } } } });
    }
    draw();
  }

  var TABS = [tab51, tab52, tab53, tab54, tab55, tab56, tab57];
  function show(i) {
    current = i;
    charts.forEach(function (c) { c.destroy(); }); charts = [];
    Array.prototype.forEach.call(tabBar.children, function (b, j) { b.className = j === i ? 'on' : ''; });
    body.innerHTML = '';
    TABS[i](body);
  }

  root.appendChild(el('p', 'rap-note', T.loading));
  fetch(root.getAttribute('data-src')).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (data) {
    D = data;
    root.innerHTML = '';
    root.appendChild(el('p', 'rap-note', T.synthetic));
    tabBar = el('div', 'rap-tabs');
    T.tabs.forEach(function (t, i) { var b = el('button', null, t); b.type = 'button'; b.addEventListener('click', function () { show(i); }); tabBar.appendChild(b); });
    root.appendChild(tabBar);
    body = el('div'); root.appendChild(body);
    show(0);
  }).catch(function () { root.innerHTML = ''; root.appendChild(el('p', 'rap-note', T.failed)); });
})();
