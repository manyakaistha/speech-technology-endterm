/* One question, rendered. Used by the quiz, the review and the past-paper browser. */
(() => {
  const R = window.SpeechRender, B = window.BANK, T = Object.fromEntries(B.topics.map(t => [t.id, t]));
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const KIND = { mcq: 'Choose one', num: 'Calculate', open: 'Written answer' }, P = Object.fromEntries(B.papers.map(p => [p.id, p]));
  const fmt = n => String(Math.round(n * 100) / 100), num4 = n => String(+n.toPrecision(5));
  const fig = (src, alt) => src ? `<figure><div class="paperfig"><img src="${esc(src)}" alt="${esc(alt)}" loading="lazy"></div></figure>` : '';
  const solfig = q => q.sf ? `<figure class="svgfig"><img src="${esc(q.sf)}" alt="${esc(q.sfa)}" loading="lazy"></figure>` : '';
  const answerText = q => q.t === 'mcq' ? q.a.join(', ') + (q.alt ? ' (or ' + q.alt.join(', ') + ', see the note)' : '') : q.t === 'num' ? q.parts.map(p => (p.l ? p.l + ': ' : '') + num4(p.v)).join('; ') : 'a written answer';
  const raw = q => q.s + (q.o ? '\n' + q.o.map(o => o[0] + '. ' + o[1]).join('\n') : '');
  const mineText = (q, a) => !Core.answered(q, a) ? 'blank' : q.t === 'mcq' ? a.join(', ') : q.t === 'num' ? q.parts.map((p, i) => (p.l ? p.l + ': ' : '') + (a[i] || 'blank')).join('; ') : (a.t || 'written on paper') + (a.m ? `\nI gave myself ${fmt(Core.grade(q, a).s)} of ${fmt(q.m)}. I did not earn: ` + (q.pts.filter((_, i) => !(a.k || []).includes(i)).map(p => p[1]).join('; ') || 'nothing missed') : '');
  window.QCard = {
    esc, fmt, T, P, KIND, answerText, mineText,
    /* o: {label, answer, reveal, graded, actions, mark}   mark: show live tick boxes for a written answer */
    html(q, o) {
      const a = o.answer, g = o.reveal ? Core.grade(q, a) : null, dis = o.reveal ? 'disabled' : '';
      let body = '';
      if (q.t === 'num') body = `<div class="parts">` + q.parts.map((p, i) => { const v = a?.[i] ?? '', ok = o.reveal && Core.hit(p, v); return `<label><span>${p.l ? R.inline(p.l) : 'Your answer'}${q.parts.length > 1 ? ` <span class="dim num">${fmt(p.m)} ${p.m === 1 ? 'mark' : 'marks'}</span>` : ''}</span><input id="n-${q.id}-${i}" type="text" inputmode="text" autocomplete="off" placeholder="e.g. 0.25 or 1/4" value="${esc(v)}" data-num="${q.id}" data-part="${i}" ${dis}>${o.reveal ? `<span class="st ${ok ? 'ok' : v ? 'no' : 'dim'}">${ok ? 'Correct: ' : 'Answer: '}${num4(p.v)}${p.alo !== undefined ? ', or ' + num4((p.alo + p.ahi) / 2) : ''}</span>` : ''}</label>`; }).join('') + '</div>';
      else if (q.t === 'mcq') body = `<div class="opts ${o.reveal ? 'locked' : ''}" role="group" aria-label="Options">` + q.o.map(([l, t]) => {
        const on = (a || []).includes(l), key = q.a.includes(l), alt = (q.alt || []).includes(l), cls = !o.reveal ? '' : key ? ' right' : alt ? ' right split' : on ? ' wrong' : '', tag = key ? 'Answer' + (on ? ', and you chose it.' : '.') : alt ? 'Also accepted.' : on ? 'You chose this.' : '';
        return `<label class="opt${cls}"><input type="radio" name="o-${q.id}" value="${l}" data-opt="${q.id}" ${on ? 'checked' : ''} ${dis}><span class="L">${l}</span><span class="T">${R.inline(t)}</span>${o.reveal ? `<span class="why">${tag ? `<span class="tag">${tag} </span>` : ''}${R.inline(q.w8?.[l] || '')}</span>` : ''}</label>`;
      }).join('') + '</div>';
      else if (!o.reveal) body = `<div class="written"><label for="t-${q.id}" class="soft">Write it on paper, as in the exam. Notes here are optional.</label><textarea id="t-${q.id}" data-text="${q.id}" rows="4">${esc(a?.t || '')}</textarea><label class="row"><input type="checkbox" data-done="${q.id}" ${a?.done ? 'checked' : ''}>I have answered this on paper</label></div>`;
      else if (a?.t) body = `<div class="written"><p class="dim" style="margin:0 0 4px">Your notes</p><p style="white-space:pre-wrap">${esc(a.t)}</p></div>`;
      const v = g && o.graded ? { right: ['ok', 'Full marks'], partial: ['ok', 'Part marks'], wrong: ['no', 'No marks'], skipped: ['no', 'Not answered'], unmarked: ['', 'Not marked yet'] }[g.st] : null, live = o.mark && q.t === 'open';
      const points = q.t === 'open' && o.reveal ? `<div class="markup"><h4>${live ? 'Mark your own answer' : 'What earns the marks'}</h4>${live ? '<p class="soft" style="margin:0 0 6px">Read the model answer below, then tick only what you actually wrote.</p>' : ''}<ul class="points">${q.pts.map(([m, t], i) => live ? `<li><label><input type="checkbox" data-pt="${q.id}" value="${i}" ${(a?.k || []).includes(i) ? 'checked' : ''}><span>${R.inline(t)}</span><span class="num">${fmt(m)}</span></label></li>` : `<li><label style="cursor:default"><span aria-hidden="true">·</span><span>${R.inline(t)}</span><span class="num">${fmt(m)}</span></label></li>`).join('')}</ul>${live ? `<button type="button" data-zero="${q.id}">${a?.m ? 'Marks saved' : 'None of these: 0 marks'}</button>` : ''}</div>` : '';
      const sol = o.reveal ? `<div class="sol">${v ? `<p class="verdict ${v[0]}" data-v="${q.id}">${v[1]}${g.st === 'unmarked' ? '' : `, ${fmt(g.s)} of ${fmt(q.m)}`}</p>` : ''}${q.flag ? `<div class="note trap"><b>About this question</b><p>${R.inline(q.flag)}</p></div>` : ''}${q.wr ? `<div class="note key"><b>Write this in the exam</b><p>${R.inline(q.wr)}</p></div>` : ''}${points}<div class="md">${R.block(q.sol)}</div>${solfig(q)}<div class="row"><button type="button" class="ask-btn" data-ask="${q.id}">Ask AI</button><a href="learn-${q.top}.html">Read the lesson: ${esc(T[q.top].name)}</a></div></div>` : '';
      return `<div class="q" id="q-${q.id}"><div class="q-head"><b>${esc(o.label)}</b><span>${fmt(q.m)} ${q.m === 1 ? 'mark' : 'marks'}</span><span>${KIND[q.t]}</span><span class="sp"></span><span>${esc(P[q.p].label)}, ${esc(q.l)}</span></div><div class="stem md">${R.block(q.s)}</div>${fig(q.f, q.fa)}${body}${sol}${o.actions || ''}</div>`;
    },
    ask(id, mine) { const q = B.byId[id]; AskAI.open({ title: `${T[q.top].name}: past-paper question (${P[q.p].label}, ${q.l})`, text: raw(q) + '\n\nAnswer given on my study site (worked out, not official): ' + answerText(q) + (q.flag ? '\nNote: ' + q.flag : '') + (Core.answered(q, mine) ? '\nMy answer: ' + mineText(q, mine) : '') + '\n\nWorked solution:\n' + q.sol }); }
  };
})();
