/* Custom listbox for every <select>.
 *
 * A native <select> popup is drawn by the OS, so it cannot be themed: on Windows
 * it opens as a grey system list that ignores every token in the design. This
 * keeps the real <select> in the DOM (value, change events and any existing
 * listener keep working) but hides it and drives it from a combobox button plus
 * a listbox popup that follows the interface.
 *
 * Keyboard: Enter/Space/Arrow opens, arrows move, Home/End jump, Enter picks,
 * Escape closes, Tab leaves, letters type-ahead. Focus never leaves the button,
 * so tab order and screen-reader announcements stay in one place.
 */
(function () {
  'use strict';

  var CHEV = '<svg class="cs-chevron" viewBox="0 0 12 8" aria-hidden="true" focusable="false"><path d="M1.4 1.6 6 6.2l4.6-4.6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  var CHECK = '<svg class="cs-check" viewBox="0 0 14 14" aria-hidden="true" focusable="false"><path d="M2.6 7.5 5.7 10.6 11.4 4.4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  var uid = 0;
  var open = null;
  var typeBuf = '';
  var typeTimer = 0;

  function textOf(opt) {
    return opt ? (opt.label || opt.text || '') : '';
  }

  function syncLabel(cs) {
    var current = cs.sel.options[cs.sel.selectedIndex];
    cs.label.textContent = textOf(current) || ' ';
    cs.btn.disabled = cs.sel.disabled;
    cs.btn.setAttribute('aria-label', (cs.caption ? cs.caption + ': ' : '') + (textOf(current) || 'Choose an option'));
  }

  function build(cs) {
    while (cs.pop.firstChild) cs.pop.removeChild(cs.pop.firstChild);
    var frag = document.createDocumentFragment();
    Array.prototype.forEach.call(cs.sel.options, function (opt, i) {
      var row = document.createElement('div');
      row.className = 'cs-opt';
      row.id = cs.id + '-o' + i;
      row.setAttribute('role', 'option');
      row.setAttribute('aria-selected', String(i === cs.sel.selectedIndex));
      if (opt.disabled) row.setAttribute('aria-disabled', 'true');
      var label = document.createElement('span');
      label.className = 'cs-opt-label';
      label.textContent = textOf(opt);
      row.appendChild(label);
      row.insertAdjacentHTML('beforeend', CHECK);
      row.addEventListener('click', function () { pick(cs, i); });
      frag.appendChild(row);
    });
    cs.pop.appendChild(frag);
    cs.rows = Array.prototype.slice.call(cs.pop.children);
  }

  function place(cs) {
    var r = cs.btn.getBoundingClientRect();
    cs.pop.style.minWidth = Math.round(r.width) + 'px';
    var ph = cs.pop.offsetHeight;
    var pw = cs.pop.offsetWidth;
    var top = r.bottom + 6;
    if (top + ph > window.innerHeight - 8) top = Math.max(8, r.top - ph - 6);
    var left = r.left;
    if (left + pw > window.innerWidth - 8) left = Math.max(8, window.innerWidth - pw - 8);
    cs.pop.style.top = Math.round(top) + 'px';
    cs.pop.style.left = Math.round(left) + 'px';
  }

  function highlight(cs, scroll) {
    cs.rows.forEach(function (row, i) { row.classList.toggle('is-active', i === cs.idx); });
    var row = cs.rows[cs.idx];
    if (row) {
      cs.btn.setAttribute('aria-activedescendant', row.id);
      if (scroll) row.scrollIntoView({ block: 'nearest' });
    } else {
      cs.btn.removeAttribute('aria-activedescendant');
    }
  }

  function openMenu(cs) {
    if (cs.btn.disabled || !cs.sel.options.length) return;
    closeMenu(false);
    document.querySelectorAll('.cs-pop').forEach(function (p) {
      if (p._sel && !p._sel.isConnected) p.remove();
    });
    syncLabel(cs);
    build(cs);
    cs.pop.hidden = false;
    cs.btn.setAttribute('aria-expanded', 'true');
    cs.idx = Math.max(0, cs.sel.selectedIndex);
    place(cs);
    highlight(cs, true);
    open = cs;
    document.addEventListener('mousedown', onDocDown, true);
    window.addEventListener('resize', closeAll);
    window.addEventListener('scroll', onScroll, true);
  }

  function closeMenu(refocus) {
    if (!open) return;
    var cs = open;
    open = null;
    cs.pop.hidden = true;
    cs.btn.setAttribute('aria-expanded', 'false');
    cs.btn.removeAttribute('aria-activedescendant');
    cs.rows = [];
    document.removeEventListener('mousedown', onDocDown, true);
    window.removeEventListener('resize', closeAll);
    window.removeEventListener('scroll', onScroll, true);
    if (refocus) cs.btn.focus({ preventScroll: true });
  }

  function closeAll() { closeMenu(false); }

  function onDocDown(e) {
    if (!open) return;
    if (open.pop.contains(e.target) || open.btn.contains(e.target)) return;
    closeMenu(false);
  }

  function onScroll(e) {
    if (!open) return;
    if (open.pop.contains(e.target)) return;
    closeMenu(false);
  }

  function pick(cs, i) {
    var opt = cs.sel.options[i];
    if (!opt || opt.disabled) return;
    cs.sel.selectedIndex = i;
    (cs.rows || []).forEach(function (row, j) { row.setAttribute('aria-selected', String(j === i)); });
    cs.sel.dispatchEvent(new Event('change', { bubbles: true }));
    syncLabel(cs);
    closeMenu(true);
  }

  function typeahead(cs, ch) {
    typeBuf += ch.toLowerCase();
    clearTimeout(typeTimer);
    typeTimer = setTimeout(function () { typeBuf = ''; }, 700);
    var n = cs.rows.length;
    for (var k = 1; k <= n; k++) {
      var i = (cs.idx + k) % n;
      if (textOf(cs.sel.options[i]).toLowerCase().indexOf(typeBuf) === 0) { cs.idx = i; highlight(cs, true); return; }
    }
  }

  function onKey(e) {
    var cs = this._cs;
    if (!cs) return;
    if (open !== cs) {
      if (e.key === 'Enter' || e.key === ' ' || e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        openMenu(cs);
      }
      return;
    }
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); cs.idx = Math.min(cs.idx + 1, cs.rows.length - 1); highlight(cs, true); break;
      case 'ArrowUp': e.preventDefault(); cs.idx = Math.max(cs.idx - 1, 0); highlight(cs, true); break;
      case 'Home': e.preventDefault(); cs.idx = 0; highlight(cs, true); break;
      case 'End': e.preventDefault(); cs.idx = cs.rows.length - 1; highlight(cs, true); break;
      case 'Enter': case ' ': e.preventDefault(); pick(cs, cs.idx); break;
      case 'Escape': e.preventDefault(); closeMenu(true); break;
      case 'Tab': closeMenu(false); break;
      default:
        if (e.key.length === 1) { e.preventDefault(); typeahead(cs, e.key); }
    }
  }

  function enhance(sel) {
    if (!sel || sel._cs || sel.multiple || sel.size > 1) return;
    var cs = { sel: sel, id: 'cs' + (++uid), idx: 0, rows: [] };

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cs-trigger';
    btn.setAttribute('role', 'combobox');
    btn.setAttribute('aria-haspopup', 'listbox');
    btn.setAttribute('aria-expanded', 'false');
    var label = document.createElement('span');
    label.className = 'cs-label';
    btn.appendChild(label);
    btn.insertAdjacentHTML('beforeend', CHEV);

    var pop = document.createElement('div');
    pop.className = 'cs-pop';
    pop.id = cs.id + '-pop';
    pop.setAttribute('role', 'listbox');
    pop.hidden = true;
    pop._sel = sel;
    btn.setAttribute('aria-controls', pop.id);

    var caption = null;
    var host = sel.parentNode;
    if (host) {
      var scope = host.classList && host.classList.contains('select-wrap') ? host.parentNode : host;
      if (scope && scope.querySelector) caption = scope.querySelector('span');
    }
    cs.caption = caption ? caption.textContent.trim() : '';

    cs.btn = btn; cs.pop = pop; cs.label = label;
    sel._cs = cs;
    btn._cs = cs;
    sel.classList.add('cs-native');
    sel.setAttribute('tabindex', '-1');
    sel.setAttribute('aria-hidden', 'true');

    host.insertBefore(btn, sel);
    document.body.appendChild(pop);
    syncLabel(cs);

    btn.addEventListener('click', function (e) {
      e.preventDefault();
      if (open === cs) closeMenu(true); else openMenu(cs);
    });
    btn.addEventListener('keydown', onKey);
    sel.addEventListener('change', function () { syncLabel(cs); });

    new MutationObserver(function () {
      syncLabel(cs);
      if (open === cs) { build(cs); highlight(cs, false); }
    }).observe(sel, { childList: true, subtree: true, attributes: true });
  }

  function scan(root) {
    if (!root || root.nodeType !== 1) return;
    if (root.tagName === 'SELECT') enhance(root);
    if (root.querySelectorAll) root.querySelectorAll('select').forEach(enhance);
  }

  function boot() {
    scan(document.body);
    new MutationObserver(function (muts) {
      muts.forEach(function (m) {
        if (m.type === 'childList') {
          m.addedNodes.forEach(scan);
          if (open && !open.sel.isConnected) closeMenu(false);
        }
      });
    }).observe(document.body, { childList: true, subtree: true });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
