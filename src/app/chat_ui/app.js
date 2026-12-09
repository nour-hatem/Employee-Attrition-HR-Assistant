const $ = id => document.getElementById(id);
const paths = {
  settings: '<path d="M4 7h7m4 0h5M4 17h2m4 0h10"/><circle cx="13" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
  attach: '<path d="m8 13 6-6a3 3 0 0 1 4 4l-8 8a5 5 0 0 1-7-7l9-9"/>',
  arrow: '<path d="M12 19V5m-6 6 6-6 6 6"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>',
  user: '<circle cx="12" cy="8" r="3"/><path d="M5 20a7 7 0 0 1 14 0"/>',
  layers: '<path d="m3 8 9-5 9 5-9 5zm0 5 9 5 9-5M3 17l9 5 9-5"/>',
  down: '<path d="m6 9 6 6 6-6"/>'
};
function icon(name) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24">' + paths[name] + '</svg>';
}
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}
const sample = [{
  role: 'user',
  text: 'What is the attrition risk for Maya Chen?',
  time: 'Today, 9:42 AM'
}, {
  role: 'assistant',
  score: 0.72,
  status: 'Elevated',
  signal: '3 signals need attention',
  text: 'The strongest signals are recent workload changes, tenure, and limited internal mobility.',
  sources: [['ML model', 'Risk score 0.72 Â· confidence 0.84'], ['ChromaDB', '3 similar retention cases found'], ['Neo4j', '2 team-level relationships checked']],
  sample: true
}];
let turns = [],
  example = true,
  busy = false,
  attached = null,
  conversation = null;
function evidence(turn) {
  const box = element('details', 'evidence'),
    toggle = element('summary'),
    head = element('div', 'summary-top');
  head.innerHTML = icon('layers') + 'Evidence behind this answer<span class="chevron">' + icon('down') + '</span>';
  const n = turn.sources.length;
  toggle.append(head, element('div', 'meta', n + ' source' + (n === 1 ? '' : 's') + (turn.sample ? ' Â· Updated 4 min ago' : '')));
  const chips = element('div', 'chips'),
    rows = element('div', 'sources');
  for (const [name, detail] of turn.sources) {
    chips.append(element('span', 'chip', name));
    const row = element('div', 'source');
    row.append(element('b', '', name), element('span', '', detail));
    rows.append(row);
  }
  toggle.append(chips);
  box.append(toggle, rows);
  toggle.setAttribute('aria-expanded', 'false');
  box.ontoggle = () => toggle.setAttribute('aria-expanded', String(box.open));
  return box;
}
function message(turn) {
  const user = turn.role === 'user',
    group = element('article', 'turn ' + turn.role);
  const label = element('div', 'byline'),
    avatar = element('span', 'avatar');
  avatar.innerHTML = user ? icon('user') : '<img src="bridge.svg" alt="">';
  label.append(avatar, element('span', '', user ? 'You' : 'Assistant'));
  if (turn.time) label.append(element('small', '', turn.time));
  if (Number.isFinite(turn.latencyMs)) {
    const duration = turn.latencyMs < 1000
      ? Math.round(turn.latencyMs) + ' ms'
      : (turn.latencyMs / 1000).toFixed(1) + ' s';
    label.append(element('small', '', 'Response time: ' + duration));
  }
  const card = element('div', user ? 'bubble' : 'answer');
  if (turn.score != null) {
    card.append(element('div', 'score-title', 'Attrition risk for this employee'));
    const row = element('div', 'score-row'),
      track = element('div', 'track'),
      fill = element('div', 'fill');
    fill.style.width = 100 * turn.score + '%';
    track.append(fill);
    if (turn.status === 'Low risk') row.classList.add('healthy');
    row.append(element('strong', 'score', String(turn.score)), track);
    card.append(row);
    const status = element('div', 'status' + (turn.status === 'Low risk' ? ' healthy' : ''));
    status.append(element('i'), turn.status);
    if (turn.signal) status.append(element('span', '', 'Â· ' + turn.signal));
    card.append(status);
  }
  card.append(element('p', turn.score != null ? 'bubble explanation' : 'bubble', turn.text));
  group.append(label, card);
  if (turn.sources?.length) group.append(evidence(turn));
  return group;
}
function render() {
  $('section').textContent = example ? 'Example conversation' : 'Conversation';
  $('history').replaceChildren(...(example ? sample : turns).map(message));
  if (!example && !turns.length) $('history').append(element('h2', '', 'What would you like to understand?'), element('p', '', 'Ask about an employee, a team pattern, or a retention signal.'));
  const suggestions = example ? ['Why is the risk elevated?', 'Compare with team average'] : ['Which retention policies apply?', 'What training is available?'];
  $('suggestions').replaceChildren(...suggestions.map(prompt => {
    const button = element('button', '', prompt);
    button.onclick = () => {
      $('question').value = prompt;
      $('question').focus();
    };
    return button;
  }));
}
function setBusy(value) {
  busy = value;
  $('send').disabled = value;
  $('reset').disabled = value;
}
$('settings').onclick = () => {
  $('preferences').hidden = !$('preferences').hidden;
  $('settings').setAttribute('aria-expanded', String(!$('preferences').hidden));
};
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('preferences').hidden) {
    $('settings').click();
    $('settings').focus();
  }
});
$('reset').onclick = async () => {
  $('settings').click();
  setBusy(true);
  try {
    if (conversation) {
      const response = await fetch('/chat/reset', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({conversation})
      });
      if (!response.ok) throw Error();
    }
    conversation = null;
    turns = [];
    example = false;
    $('question').value = '';
    clearFile();
    render();
    $('question').focus();
  } catch {
    $('attachment').textContent = 'Couldn’t clear this conversation. Try again.';
  } finally {
    setBusy(false);
  }
};
function clearFile() {
  attached = null;
  $('file').value = '';
  $('attachment').replaceChildren();
}
$('attach').onclick = () => $('file').click();
$('file').onchange = async () => {
  const file = $('file').files[0];
  if (!file) return;
  clearFile();
  try {
    if (file.size > 102400) throw Error();
    const obj = JSON.parse(await file.text());
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw Error();
    attached = obj;
    const remove = element('button', '', 'Remove');
    remove.onclick = clearFile;
    $('attachment').append(file.name + ' ', remove);
  } catch {
    $('attachment').textContent = 'Choose a JSON file containing one employee record (up to 100 KB).';
  }
};
$('composer').onsubmit = async e => {
  e.preventDefault();
  const text = $('question').value.trim();
  if (!text || busy) return;
  const startedAt = performance.now();
  const payload = {question: text, conversation, features: attached, example};
  setBusy(true);
  example = false;
  const time = new Date().toLocaleTimeString([], {
    hour: 'numeric',
    minute: '2-digit'
  });
  turns = [...turns, {
    role: 'user',
    text,
    time
  }];
  render();
  const dots = element('div', 'answer typing');
  dots.setAttribute('aria-label', 'Assistant is responding');
  dots.innerHTML = '<i></i><i></i><i></i>';
  $('history').append(dots);
  clearFile();
  $('question').value = '';
  try {
    const response = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    if (response.status === 410) {
      turns.push({role: 'assistant', text: 'This conversation expired. Start a new conversation in settings.'});
    } else {
      if (!response.ok) throw Error();
      const result = await response.json();
      conversation = result.conversation;
      turns.push({...result.answer, latencyMs: performance.now() - startedAt});
    }
  } catch {
    turns.push({role: 'assistant', text: 'I couldn’t complete that analysis. Try again, or include the employee ID.'});
  } finally {
    setBusy(false);
    render();
    $('history').lastElementChild?.scrollIntoView({block: 'nearest'});
  }
};
$('question').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $('composer').requestSubmit();
  }
};
render();
