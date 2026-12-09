const $ = id => document.getElementById(id);
$('theme').value = document.documentElement.style.colorScheme || 'system';
const deviceDark = window.matchMedia('(prefers-color-scheme: dark)');
function darkModeActive() {
  return $('theme').value === 'dark' || ($('theme').value === 'system' && deviceDark.matches);
}
function updateThemeButton() {
  const dark = darkModeActive();
  const button = $('toggle-theme');
  button.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
  button.setAttribute('aria-label', button.title);
  button.innerHTML = icon(dark ? 'sun' : 'moon');
}
function setTheme(choice) {
  $('theme').value = choice;
  document.documentElement.style.colorScheme = choice === 'system' ? '' : choice;
  try {
    localStorage.setItem('hr-chat-theme', choice);
  } catch { /* Keep the choice active for this visit. */ }
  updateThemeButton();
}
const paths = {
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  moon: '<path d="M20.4 14.4A8.5 8.5 0 0 1 9.6 3.6a8.5 8.5 0 1 0 10.8 10.8Z"/>',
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
$('theme').onchange = () => setTheme($('theme').value);
$('toggle-theme').onclick = () => setTheme(darkModeActive() ? 'light' : 'dark');
deviceDark.addEventListener('change', updateThemeButton);
updateThemeButton();
function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}
let turns = [],
  busy = false,
  attached = null,
  conversation = null;
function evidence(turn) {
  const box = element('details', 'evidence'),
    toggle = element('summary'),
    head = element('div', 'summary-top');
  head.innerHTML = icon('layers') + 'Evidence behind this answer<span class="chevron">' + icon('down') + '</span>';
  const n = turn.sources.length;
  toggle.append(head, element('div', 'meta', n + ' source' + (n === 1 ? '' : 's')));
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
// Build reply content with text nodes so model output cannot insert HTML.
function inlineText(parent, text) {
  const tokens = /(`[^`\n]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  let offset = 0;
  for (const match of text.matchAll(tokens)) {
    parent.append(text.slice(offset, match.index));
    const token = match[0];
    const bold = token.startsWith('**');
    const tag = bold ? 'strong' : token.startsWith('`') ? 'code' : 'em';
    parent.append(element(tag, '', token.slice(bold ? 2 : 1, bold ? -2 : -1)));
    offset = match.index + token.length;
  }
  parent.append(text.slice(offset));
}

function formattedReply(text) {
  const body = element('div', 'reply-body');
  let list = null;
  let paragraph = null;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim().replace(/\\([#*`-])/g, '$1');
    const item = line.match(/^([-*+]|\d+\.)\s+(.+)$/);
    if (item) {
      const tag = /\d/.test(item[1]) ? 'ol' : 'ul';
      if (list?.localName !== tag) {
        list = element(tag);
        body.append(list);
      }
      const li = element('li');
      inlineText(li, item[2]);
      list.append(li);
      paragraph = null;
      continue;
    }
    list = null;
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    if (heading) {
      const title = element('h3');
      inlineText(title, heading[1]);
      body.append(title);
    } else if (/^-{3,}$/.test(line)) {
      body.append(element('hr'));
    } else if (line) {
      if (!paragraph) {
        paragraph = element('p');
        body.append(paragraph);
      } else {
        paragraph.append(element('br'));
      }
      inlineText(paragraph, line);
      continue;
    }
    paragraph = null;
  }
  return body;
}

function fileBadge(name) {
  const badge = element('span', 'file-badge');
  badge.innerHTML = icon('attach');
  badge.append(element('span', '', 'Attached: ' + name));
  return badge;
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
  if (user) {
    card.append(element('p', 'bubble', turn.text));
    if (turn.fileName) card.append(fileBadge(turn.fileName));
  } else {
    const reply = formattedReply(turn.text);
    if (turn.score != null) reply.classList.add('explanation');
    card.append(reply);
  }
  group.append(label, card);
  if (turn.sources?.length) group.append(evidence(turn));
  if (turn.employee_features) {
    const details = element('details', 'evidence');
    details.append(element('summary', '', 'Employee data used (JSON)'),
      element('pre', 'record-json', JSON.stringify(turn.employee_features, null, 2)));
    group.append(details);
  }
  return group;
}
function render() {
  const empty = turns.length === 0;
  $('welcome').hidden = !empty;
  $('section').hidden = empty;
  $('history').replaceChildren(...turns.map(message));
  const suggestions = empty
    ? ['What does the handbook say about overtime?', 'Which roles are in Sales?']
    : ['Which retention policies apply?', 'What training is available?'];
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
  $('attach').disabled = value;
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
  setBusy(true);
  $('attachment').textContent = 'Reading ' + file.name + '…';
  try {
    if (file.size > 102400) throw Error();
    const obj = JSON.parse(await file.text());
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw Error();
    attached = {name: file.name, features: obj};
    const remove = element('button', '', 'Remove');
    remove.type = 'button';
    remove.setAttribute('aria-label', 'Remove ' + file.name);
    remove.onclick = clearFile;
    $('attachment').replaceChildren(fileBadge(file.name), remove);
  } catch {
    $('attachment').textContent = 'Choose a JSON file containing one employee record (up to 100 KB).';
  } finally {
    setBusy(false);
  }
};
$('composer').onsubmit = async e => {
  e.preventDefault();
  const text = $('question').value.trim();
  if (!text || busy) return;
  const startedAt = performance.now();
  const payload = {question: text, conversation, features: attached?.features ?? null};
  setBusy(true);
  const time = new Date().toLocaleTimeString([], {
    hour: 'numeric',
    minute: '2-digit'
  });
  turns = [...turns, {
    role: 'user',
    fileName: attached?.name,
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
