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
      row.addEventListener('mouseenter', function () {
        if (open !== cs || cs.idx === i) return;
        cs.idx = i;
        highlight(cs, false);
      });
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
    if (!cs.pop.isConnected) document.body.appendChild(cs.pop);
    syncLabel(cs);
    build(cs);
    cs.pop.hidden = false;
    cs.btn.setAttribute('aria-expanded', 'true');
    cs.idx = Math.max(0, cs.sel.selectedIndex);
    place(cs);
    highlight(cs, true);
    open = cs;
    document.addEventListener('mousedown', onDocDown, true);
    window.addEventListener('resize', onResize);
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
    window.removeEventListener('resize', onResize);
    window.removeEventListener('scroll', onScroll, true);
    if (refocus) cs.btn.focus({ preventScroll: true });
  }

  function onResize() { if (open) place(open); }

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
    var changed = cs.sel.selectedIndex !== i;
    cs.sel.selectedIndex = i;
    (cs.rows || []).forEach(function (row, j) { row.setAttribute('aria-selected', String(j === i)); });
    if (changed) cs.sel.dispatchEvent(new Event('change', { bubbles: true }));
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
      var opt = cs.sel.options[i];
      if (opt && !opt.disabled && textOf(opt).toLowerCase().indexOf(typeBuf) === 0) {
        cs.idx = i;
        highlight(cs, true);
        return;
      }
    }
  }

  function step(cs, delta) {
    var n = cs.rows.length;
    var i = cs.idx;
    for (var k = 0; k < n; k++) {
      i = (i + delta + n) % n;
      var opt = cs.sel.options[i];
      if (opt && !opt.disabled) { cs.idx = i; break; }
    }
    highlight(cs, true);
  }

  function edge(cs, dir) {
    var n = cs.rows.length;
    for (var k = 0; k < n; k++) {
      var i = dir > 0 ? k : n - 1 - k;
      var opt = cs.sel.options[i];
      if (opt && !opt.disabled) { cs.idx = i; break; }
    }
    highlight(cs, true);
  }

  function onKey(e) {
    var cs = this._cs;
    if (!cs) return;
    if (open !== cs) {
      if (e.key === 'Enter' || e.key === ' ' || e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'F4') {
        e.preventDefault();
        openMenu(cs);
      } else if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) {
        // A native select jumps to a matching option without opening.
        var hit = -1;
        var probe = e.key.toLowerCase();
        e.preventDefault();
        Array.prototype.some.call(cs.sel.options, function (opt, i) {
          if (!opt.disabled && textOf(opt).toLowerCase().indexOf(probe) === 0) { hit = i; return true; }
          return false;
        });
        if (hit >= 0) pick(cs, hit);
      }
      return;
    }
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); step(cs, 1); break;
      case 'ArrowUp': e.preventDefault(); step(cs, -1); break;
      case 'Home': e.preventDefault(); edge(cs, 1); break;
      case 'End': e.preventDefault(); edge(cs, -1); break;
      case 'Enter': case ' ': e.preventDefault(); pick(cs, cs.idx); break;
      case 'Escape': e.preventDefault(); closeMenu(true); break;
      case 'Tab': closeMenu(false); break;
      default:
        if (e.key.length === 1 && !e.metaKey && !e.ctrlKey) { e.preventDefault(); typeahead(cs, e.key); }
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
    btn.addEventListener('pointerenter', function () { if (open !== cs) syncLabel(cs); });
    if (caption && caption.tagName === 'SPAN') {
      caption.style.cursor = 'pointer';
      caption.addEventListener('click', function (e) { e.preventDefault(); openMenu(cs); });
    }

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
      // A page render replaces its selects; drop the popups they owned.
      document.querySelectorAll('.cs-pop').forEach(function (p) {
        if (p._sel && !p._sel.isConnected) p.remove();
      });
    }).observe(document.body, { childList: true, subtree: true });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
