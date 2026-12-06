"""Equity › Watch-list: TradingView-style screen.

Left: a large TradingView chart of the selected symbol. Right: the watch-list panel
(list picker, menus to create lists / categories / symbols, then one list with a single
header and collapsible categories: last / change / change %). Click a row to chart it;
drag rows and category titles to reorder. Lists are stored in user_data/watchlists.json
(see core/watchlist.py), so they survive restarts.
"""
from __future__ import annotations

import html
from functools import partial

import pandas as pd
import streamlit as st

from core import data
from core import watchlist as wl
from core.config import TV_INTERVALS, TV_STUDIES, TV_STYLES
from core.ui import GREY, GREEN, RED, tradingview_widget

CHART_HEIGHT = 700
PANEL_LIST_HEIGHT = 740
# Popover buttons of the toolbar: compact, icon centred
PANEL_CSS = """<style>
.st-key-wl_panel [data-testid="stPopoverButton"] {
  padding: 0.25rem 0; min-height: 2.25rem; justify-content: center; }
</style>"""

# TradingView-like list: one sticky header, collapsible category titles, dense rows.
# Built with DOM APIs (textContent), so user-typed names are never parsed as HTML.
LIST_CSS = """
.wl { font-family: inherit; font-size: 13px; color: #d4d7dc; }
.row { display: grid; grid-template-columns: minmax(0, 1fr) 74px 64px 64px;
  column-gap: 6px; align-items: center; height: 26px; padding: 0 8px; }
.row span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.head { position: sticky; top: 0; z-index: 2; height: 30px; background: #0b0d10;
  color: #8b929c; font-size: 12px; border-bottom: 1px solid #262c35; }
.head span:not(:first-child), .num { text-align: right; }
.cat-title { display: flex; align-items: center; gap: 9px; height: 30px; padding: 0 10px;
  color: #8b929c; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em;
  border-top: 1px solid #262c35; cursor: pointer; user-select: none; }
.cat:first-of-type .cat-title { border-top: none; }
.cat-title:hover { color: #d4d7dc; }
.chev { width: 5px; height: 5px; border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor; transform: rotate(45deg) translateY(-2px);
  transition: transform 0.12s; }
.cat.closed .chev { transform: rotate(-45deg); }
.cat.closed .cat-body { display: none; }
.cat-body { padding-bottom: 4px; }
.item { cursor: pointer; border-radius: 3px; }
.item:hover { background: #181c22; }
.item.sel { background: rgba(56, 189, 248, 0.16); }
.sym { font-weight: 600; }
.up { color: #38bdf8; } .down { color: #ef4444; } .flat { color: #8b929c; }
.empty { padding: 0 8px 6px 24px; color: #5d646e; font-size: 12px; }
.cat-body:has(> .item) > .empty { display: none; }
.cat-title { cursor: grab; }
.dragging { opacity: 0.35; }
.dragging.cat .cat-body { display: none; }
.cat-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tools { margin-left: auto; display: flex; gap: 2px; }
.tool { display: none; align-items: center; justify-content: center; width: 20px; height: 20px;
  padding: 0; border: 0; border-radius: 3px; background: transparent; color: #8b929c;
  cursor: pointer; }
.tool svg { width: 14px; height: 14px; }
.tool:hover { background: #262c35; color: #d4d7dc; }
.tool.danger:hover { color: #ef4444; }
.cat-title:hover .tool { display: flex; }
.item { position: relative; }
.item .del { position: absolute; right: 4px; top: 3px; background: #181c22; }
.item.sel .del { background: #142833; }
.item:hover .del { display: flex; }
.item .del:hover { background: #262c35; }
.rename { flex: 1; min-width: 0; height: 22px; padding: 1px 6px; font: inherit; font-size: 12px;
  color: #d4d7dc; background: #12151a; border: 1px solid #38bdf8; border-radius: 3px;
  outline: none; }
"""
LIST_JS = r"""
export default function ({ data, parentElement, setTriggerValue }) {
  parentElement.querySelectorAll('.wl').forEach((n) => n.remove());
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const svg = (d) => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    + 'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' + d + '</svg>';
  const ICON_EDIT = svg('<path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>');
  const ICON_TRASH = svg('<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>');
  const ICON_X = svg('<path d="M6 6l12 12M18 6L6 18"/>');
  const tool = (cls, icon, tip, onClick) => {
    const b = el('button', 'tool ' + cls);
    b.type = 'button';
    b.innerHTML = icon;
    b.title = tip;
    b.draggable = false;
    b.onclick = (e) => { e.stopPropagation(); onClick(); };
    return b;
  };
  const root = el('div', 'wl');
  const head = el('div', 'row head');
  ['Symbol', 'Last', 'Chg', 'Chg%'].forEach((t) => head.appendChild(el('span', null, t)));
  root.appendChild(head);

  const store = 'gmm-wl-collapsed:' + data.list;
  let collapsed = {};
  try { collapsed = JSON.parse(localStorage.getItem(store) || '{}'); } catch (e) {}

  data.cats.forEach((cat) => {
    const sec = el('div', 'cat' + (collapsed[cat.name] ? ' closed' : ''));
    sec.dataset.name = cat.name;
    const title = el('div', 'cat-title');
    title.draggable = true;
    title.title = 'Click to fold · double-click to rename · drag to reorder';
    title.appendChild(el('span', 'chev'));
    const name = el('span', 'cat-name', cat.name);
    title.appendChild(name);
    const rename = () => {
      const input = el('input', 'rename');
      input.value = cat.name;
      input.maxLength = 40;
      title.draggable = false;
      tools.style.visibility = 'hidden';
      name.replaceWith(input);
      input.focus();
      input.select();
      let done = false;
      const finish = (save) => {
        if (done) return;
        done = true;
        const v = input.value.trim().replace(/\s+/g, ' ');
        input.replaceWith(name);
        tools.style.visibility = '';
        title.draggable = true;
        if (save && v && v !== cat.name) {
          name.textContent = v;
          setTriggerValue('edit', { action: 'rename_cat', old: cat.name, name: v });
        }
      };
      input.onkeydown = (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') finish(true);
        else if (e.key === 'Escape') finish(false);
      };
      input.onblur = () => finish(true);
      input.onclick = (e) => e.stopPropagation();
    };
    const tools = el('span', 'tools');
    tools.appendChild(tool('', ICON_EDIT, 'Rename category', rename));
    tools.appendChild(tool('danger', ICON_TRASH, 'Delete category', () => {
      const n = cat.rows.length;
      const msg = 'Delete the category "' + cat.name + '"'
        + (n ? ' and its ' + n + ' symbol' + (n > 1 ? 's' : '') : '') + '?';
      if (window.confirm(msg)) setTriggerValue('edit', { action: 'delete_cat', name: cat.name });
    }));
    title.appendChild(tools);
    title.ondblclick = (e) => { e.preventDefault(); rename(); };
    title.onclick = () => {
      sec.classList.toggle('closed');
      collapsed[cat.name] = sec.classList.contains('closed');
      try { localStorage.setItem(store, JSON.stringify(collapsed)); } catch (e) {}
    };
    sec.appendChild(title);
    const body = el('div', 'cat-body');
    body.appendChild(el('div', 'empty', 'Empty · drop a symbol here'));
    cat.rows.forEach((r) => {
      const row = el('div', 'row item' + (r.tv === data.selected ? ' sel' : ''));
      row.draggable = true;
      row.dataset.tv = r.tv;
      row.title = (r.name ? r.tv + ' · ' + r.name : r.tv) + '  (drag to move)';
      row.appendChild(el('span', 'sym', r.sym));
      row.appendChild(el('span', 'num', r.last));
      row.appendChild(el('span', 'num ' + r.dir, r.chg));
      row.appendChild(el('span', 'num ' + r.dir, r.pct));
      row.appendChild(tool('danger del', ICON_X, 'Remove ' + r.sym + ' from the watch-list',
        () => {
          row.remove();
          setTriggerValue('edit', { action: 'remove', tv: r.tv });
        }));
      row.onclick = () => {
        root.querySelectorAll('.sel').forEach((n) => n.classList.remove('sel'));
        row.classList.add('sel');
        setTriggerValue('pick', r.tv);
      };
      body.appendChild(row);
    });
    sec.appendChild(body);
    root.appendChild(sec);
  });

  // Drag & drop: the dragged row / category moves live in the DOM while hovering;
  // on release its final position is sent to Python, which saves it.
  let drag = null;
  const itemsOf = (body) => [...body.querySelectorAll(':scope > .item')];
  const catsOf = () => [...root.querySelectorAll(':scope > .cat')];
  const before = (e, node) => {
    const r = node.getBoundingClientRect();
    return e.clientY < r.top + r.height / 2;
  };
  root.addEventListener('dragstart', (e) => {
    const row = e.target.closest('.item');
    const title = e.target.closest('.cat-title');
    if (row) {
      drag = { kind: 'item', el: row, from: row.parentElement,
               idx: itemsOf(row.parentElement).indexOf(row) };
    } else if (title) {
      const sec = title.parentElement;
      drag = { kind: 'cat', el: sec, idx: catsOf().indexOf(sec) };
    } else {
      return;
    }
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', drag.kind);
    requestAnimationFrame(() => drag && drag.el.classList.add('dragging'));
  });
  root.addEventListener('dragover', (e) => {
    if (!drag) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (drag.kind === 'item') {
      const over = e.target.closest('.item, .cat-title, .cat-body');
      if (!over || over === drag.el) return;
      if (over.classList.contains('item')) {
        over.parentElement.insertBefore(drag.el, before(e, over) ? over : over.nextSibling);
      } else if (over.classList.contains('cat-title')) {
        const body = over.parentElement.querySelector('.cat-body');
        body.insertBefore(drag.el, body.querySelector(':scope > .item'));
      } else if (!itemsOf(over).length) {
        over.appendChild(drag.el);
      }
    } else {
      const over = e.target.closest('.cat');
      if (!over || over === drag.el) return;
      root.insertBefore(drag.el, before(e, over) ? over : over.nextSibling);
    }
  });
  root.addEventListener('drop', (e) => e.preventDefault());
  root.addEventListener('dragend', () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    d.el.classList.remove('dragging');
    if (d.kind === 'item') {
      const body = d.el.parentElement;
      const idx = itemsOf(body).indexOf(d.el);
      if (body !== d.from || idx !== d.idx) {
        setTriggerValue('move', { kind: 'item', tv: d.el.dataset.tv,
                                  cat: body.parentElement.dataset.name, index: idx });
      }
    } else {
      const idx = catsOf().indexOf(d.el);
      if (idx !== d.idx) setTriggerValue('move', { kind: 'cat', name: d.el.dataset.name, index: idx });
    }
  });
  parentElement.appendChild(root);
}
"""
WATCHLIST = st.components.v2.component("gmm_watchlist", css=LIST_CSS, js=LIST_JS)

# Symbol search with suggestions (＋ menu): typing sends the query to Python (debounced),
# Python answers with Yahoo search hits mapped to TradingView symbols, a click adds one.
SEARCH_CSS = """
.ws { font-family: inherit; font-size: 13px; color: #d4d7dc; }
.ws input { box-sizing: border-box; width: 100%; height: 38px; padding: 0 12px;
  font: inherit; color: #d4d7dc; background: #151920; border: 1px solid #262c35;
  border-radius: 8px; outline: none; }
.ws input:focus { border-color: #38bdf8; }
.res { margin-top: 6px; max-height: 330px; overflow-y: auto; }
.hit { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 10px;
  padding: 6px 8px; border-radius: 6px; cursor: pointer; }
.hit:hover, .hit.on { background: #1d2530; }
.hit .tk { font-weight: 700; }
.hit .ex { color: #38bdf8; margin-left: 6px; font-size: 11px; }
.hit .nm { grid-column: 1; color: #8b929c; font-size: 12px; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.hit .ty { grid-row: 1 / span 2; grid-column: 2; align-self: center; color: #8b929c;
  font-size: 11px; text-align: right; }
.msg { padding: 8px; color: #5d646e; font-size: 12px; }
"""
SEARCH_JS = r"""
export default function (component) {
  const { data, parentElement } = component;
  let root = parentElement.querySelector('.ws');
  if (!root) {
    root = document.createElement('div');
    root.className = 'ws';
    const input = document.createElement('input');
    input.type = 'text';
    input.placeholder = 'Name or ticker: LVMH, Apple, PSP5, Bitcoin, gold ETC…';
    input.autocomplete = 'off';
    input.spellcheck = false;
    const res = document.createElement('div');
    res.className = 'res';
    root.append(input, res);
    parentElement.appendChild(root);
    let timer = null;
    input.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(() => root.api.setStateValue('q', input.value.trim()), 300);
    });
    input.addEventListener('keydown', (e) => {
      const hits = [...res.querySelectorAll('.hit')];
      if (!hits.length) return;
      let i = hits.findIndex((h) => h.classList.contains('on'));
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        i = e.key === 'ArrowDown' ? Math.min(i + 1, hits.length - 1) : Math.max(i - 1, 0);
        hits.forEach((h, k) => h.classList.toggle('on', k === i));
        hits[i].scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'Enter') {
        e.preventDefault();
        (hits[i] || hits[0]).click();
      }
    });
    setTimeout(() => input.focus(), 50);
  }
  root.api = component;
  const input = root.querySelector('input');
  const res = root.querySelector('.res');
  if ((data.q || '') !== input.value.trim()) return;   // results of an older query
  res.replaceChildren();
  const add = (tag, cls, text, parent) => {
    const e = document.createElement(tag);
    e.className = cls;
    e.textContent = text;
    parent.appendChild(e);
    return e;
  };
  if (data.error) { add('div', 'msg', data.error, res); return; }
  if (data.q && data.q.length >= 2 && !data.results.length) {
    add('div', 'msg', 'No match. Try another spelling, or the manual entry below.', res);
  }
  data.results.forEach((r, k) => {
    const hit = add('div', 'hit' + (k === 0 ? ' on' : ''), '', res);
    hit.title = r.tv + '  ·  Yahoo: ' + r.yahoo;
    const top = add('div', '', '', hit);
    add('span', 'tk', r.tv.split(':')[1], top);
    add('span', 'ex', r.tv.split(':')[0] + ' · ' + r.exch, top);
    add('div', 'ty', r.type, hit);
    add('div', 'nm', r.name, hit);
    hit.onclick = () => {
      root.api.setTriggerValue('choose', r);
      input.value = '';
      res.replaceChildren();
      root.api.setStateValue('q', '');
      input.focus();
    };
  });
}
"""
SEARCH = st.components.v2.component("gmm_symbol_search", css=SEARCH_CSS, js=SEARCH_JS)
ss = st.session_state


# --------------------------------------------------------------------------
# Callbacks: every change re-reads the file, applies one mutation, saves
# --------------------------------------------------------------------------
def _apply(fn, *args, ok: str | None = None):
    doc = wl.load()
    try:
        result = fn(doc, *args)
        wl.save(doc)
    except ValueError as e:
        st.toast(str(e), icon=":material/error:")
        return None, doc
    except OSError as e:
        st.toast(f"Could not save the watch-list file ({e}).", icon=":material/error:")
        return None, doc
    ss.wl_active = doc["active"]
    if ok:
        st.toast(ok, icon=":material/check:")
    return result, doc


def _set_active():
    _apply(lambda d: d.__setitem__("active", ss.wl_active))


def _new_list():
    name, _ = _apply(wl.add_list, ss.wl_new_list)
    if name:
        st.toast(f"Watch-list '{name}' created.", icon=":material/check:")


def _rename_list(old: str, key: str):
    _apply(wl.rename_list, old, ss[key], ok="Watch-list renamed.")


def _delete_list(name: str):
    if not ss.get("wl_del_list_ok"):
        st.toast("Tick the confirmation box first.", icon=":material/warning:")
        return
    _apply(wl.delete_list, name, ok=f"Watch-list '{name}' deleted.")
    ss.wl_del_list_ok = False


def _new_category(lst: str):
    _apply(wl.add_category, lst, ss.wl_new_cat, ok="Category created.")


def _add_symbol(lst: str):
    item, _ = _apply(wl.add_item, lst, ss.wl_add_cat, ss.wl_add_tv, ss.wl_add_yahoo,
                     ss.wl_add_label)
    if item:
        ss.wl_symbol = item["tv"]
        hint = "" if item["yahoo"] else " (no Yahoo ticker: quotes unavailable)"
        st.toast(f"{item['tv']} added{hint}.", icon=":material/check:")
        ss.wl_refresh = True


def _on_choose(lst: str):
    hit = _event("wl_search", "choose")
    if not isinstance(hit, dict):
        return
    item, _ = _apply(wl.add_item, lst, ss.wl_add_cat, str(hit.get("tv")),
                     str(hit.get("yahoo") or ""), str(hit.get("name") or ""))
    if item:
        ss.wl_symbol = item["tv"]
        st.toast(f"{item['tv']} added to {ss.wl_add_cat}.", icon=":material/check:")
        ss.wl_refresh = True


def _rename_category(lst: str):
    name, _ = _apply(wl.rename_category, lst, ss.wl_ed_cat, ss.wl_ed_cat_name,
                     ok="Category renamed.")
    if name:
        ss.wl_ed_cat = name


def _move_category(lst: str, step: int):
    _apply(wl.move_category, lst, ss.wl_ed_cat, step)


def _delete_category(lst: str):
    if not ss.get("wl_del_cat_ok"):
        st.toast("Tick the confirmation box first.", icon=":material/warning:")
        return
    _apply(wl.delete_category, lst, ss.wl_ed_cat, ok="Category deleted.")
    ss.wl_del_cat_ok = False


def _move_item(lst: str):
    _apply(wl.move_item, lst, ss.wl_ed_item, ss.wl_ed_target, ok="Symbol moved.")


def _remove_item(lst: str):
    _apply(wl.remove_item, lst, ss.wl_ed_item, ok="Symbol removed.")


def _event(key: str, name: str):
    state = ss.get(key)
    return state.get(name) if hasattr(state, "get") else getattr(state, name, None)


def _on_pick(key: str):
    pick = _event(key, "pick")
    if pick:
        ss.wl_symbol = pick


def _on_edit(key: str, lst: str):
    """Rename / delete a category or remove a symbol from the list component."""
    ev = _event(key, "edit")
    if not isinstance(ev, dict):
        return
    action = ev.get("action")
    if action == "rename_cat":
        _apply(wl.rename_category, lst, str(ev.get("old")), str(ev.get("name")),
               ok="Category renamed.")
    elif action == "delete_cat":
        _apply(wl.delete_category, lst, str(ev.get("name")), ok="Category deleted.")
    elif action == "remove":
        tv = str(ev.get("tv"))
        _apply(wl.remove_item, lst, tv, ok=f"{tv} removed.")


def _on_move(key: str, lst: str):
    """Drag & drop from the list component: save the new position."""
    move = _event(key, "move")
    if not isinstance(move, dict):
        return
    if move.get("kind") == "item":
        _apply(wl.place_item, lst, str(move.get("tv")), str(move.get("cat")), move.get("index"))
    elif move.get("kind") == "cat":
        _apply(wl.place_category, lst, str(move.get("name")), move.get("index"))


# --------------------------------------------------------------------------
# Quotes
# --------------------------------------------------------------------------
def _quotes(tickers: tuple[str, ...]) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        q = data.yf_spark(tickers, "1d", "5m")[["short_name", "currency", "last", "prev"]]
    except Exception:  # noqa: BLE001 - the panel still works without quotes
        q = pd.DataFrame(columns=["short_name", "currency", "last", "prev"])
    # The spark endpoint skips some symbols (futures such as GC=F): daily closes instead
    missing = tuple(t for t in tickers if t not in q.index)
    if missing:
        try:
            closes = data.yf_close(missing, period="5d", interval="1d")
            extra = pd.DataFrame({t: {"last": s.iloc[-1], "prev": s.iloc[-2]}
                                  for t, s in ((t, closes[t].dropna()) for t in closes)
                                  if len(s) >= 2}).T
            q = pd.concat([q, extra]) if not extra.empty else q
        except Exception:  # noqa: BLE001
            pass
    q = q.copy()
    q["last"] = pd.to_numeric(q["last"], errors="coerce")
    q["prev"] = pd.to_numeric(q["prev"], errors="coerce")
    q["abs"] = q["last"] - q["prev"]
    q["pct"] = q["abs"] / q["prev"] * 100
    return q


def _quote(q: pd.DataFrame, yahoo: str) -> tuple[float, float, float, str]:
    if not yahoo or q.empty or yahoo not in q.index:
        return float("nan"), float("nan"), float("nan"), ""
    r = q.loc[yahoo]
    ccy = r.get("currency")
    return r["last"], r["abs"], r["pct"], ccy if isinstance(ccy, str) else ""


def _trim(s: str) -> str:
    """Drop trailing zeros but keep 2 decimals: 59.520 -> 59.52, 40.755 stays."""
    head, _, dec = s.partition(".")
    return f"{head}.{dec.rstrip('0').ljust(2, '0')}" if dec else s


def _fmt_price(v: float) -> str:
    if pd.isna(v):
        return "–"
    if abs(v) >= 1000:
        return f"{v:,.2f}"
    return _trim(f"{v:.4f}" if abs(v) < 10 else f"{v:.3f}")


def _fmt_chg(v: float, pct: bool = False) -> str:
    if pd.isna(v):
        return "–"
    if pct:
        return f"{v:+.2f}%"
    if abs(v) >= 1000:
        return f"{v:+,.0f}"
    return _trim(f"{v:+.4f}" if abs(v) < 1 else f"{v:+.3f}" if abs(v) < 10 else f"{v:+.2f}")


# --------------------------------------------------------------------------
# Right panel
# --------------------------------------------------------------------------
def _lists_menu(doc: dict, lst: str):
    with st.form("wl_form_new_list", clear_on_submit=True, border=False):
        st.text_input("New watch-list", key="wl_new_list", placeholder="e.g. PEA, Crypto, Gold")
        st.form_submit_button("Create watch-list", icon=":material/playlist_add:",
                              on_click=_new_list, width="stretch")
    st.divider()
    key = f"wl_rename_list_{lst}"
    st.text_input(f"Rename '{lst}'", value=lst, key=key)
    st.button("Rename", key="wl_btn_ren_list", on_click=_rename_list, args=(lst, key), width="stretch")
    st.divider()
    st.checkbox(f"Confirm: delete '{lst}' and all its symbols", key="wl_del_list_ok",
                disabled=len(doc["lists"]) <= 1)
    st.button("Delete watch-list", key="wl_btn_del_list", icon=":material/delete:", on_click=_delete_list,
              args=(lst,), width="stretch", disabled=len(doc["lists"]) <= 1,
              help="At least one watch-list is kept." if len(doc["lists"]) <= 1 else None)


@st.fragment
def _symbol_menu(cats: list[dict], lst: str):
    """Runs as a fragment: each search keystroke reruns only this menu, not the page."""
    if ss.pop("wl_refresh", False):
        st.rerun(scope="app")          # a symbol was added: redraw the list too
    if not cats:
        st.info("Create a category first.")
        return
    st.selectbox("Add to category", [c["name"] for c in cats], key="wl_add_cat")
    q = str(_event("wl_search", "q") or "").strip()
    results, error = [], None
    if len(q) >= 2:
        try:
            results = data.symbol_search(q)
        except Exception:  # noqa: BLE001
            error = "Search unavailable right now (Yahoo). Use the manual entry below."
    st.caption("Search by name or ticker, then click a result (↑ ↓ Enter work too).")
    SEARCH(data={"q": q, "results": results, "error": error}, key="wl_search",
           default={"q": ""}, on_q_change=lambda: None,
           on_choose_change=partial(_on_choose, lst))

    with st.expander("Manual entry (TradingView symbol)"):
        with st.form("wl_form_add", clear_on_submit=True, border=False):
            st.text_input("TradingView symbol", key="wl_add_tv",
                          placeholder="EURONEXT:CW8, NASDAQ:AAPL, XETR:4GLD",
                          help="EXCHANGE:TICKER as shown in TradingView's symbol search.")
            st.text_input("Yahoo ticker (optional)", key="wl_add_yahoo",
                          placeholder="auto: CW8.PA, AAPL, 4GLD.DE, BTC-USD",
                          help="Used for the last price and change. Left empty, it is "
                               "derived from the TradingView symbol (EURONEXT is assumed "
                               "to be Paris: type e.g. IWDA.AS for Amsterdam).")
            st.text_input("Name (optional)", key="wl_add_label",
                          placeholder="e.g. Amundi MSCI World")
            st.form_submit_button("Add to watch-list", icon=":material/add:",
                                  on_click=_add_symbol, args=(lst,), type="primary",
                                  width="stretch")


def _category_menu(lst: str):
    with st.form("wl_form_new_cat", clear_on_submit=True, border=False):
        st.text_input("New category", key="wl_new_cat",
                      placeholder="e.g. ETF S&P 500, Gold ETC, Crypto")
        st.form_submit_button("Create category", icon=":material/create_new_folder:",
                              on_click=_new_category, args=(lst,), width="stretch")


def _edit_menu(cats: list[dict], lst: str):
    if not cats:
        st.caption("Nothing to edit yet.")
        return
    names = [c["name"] for c in cats]
    st.markdown("**Category**")
    if ss.get("wl_ed_cat") not in names:
        ss.wl_ed_cat = names[0]
    st.selectbox("Category", names, key="wl_ed_cat", label_visibility="collapsed")
    st.text_input("New name", key="wl_ed_cat_name", placeholder="rename to…")
    b1, b2, b3 = st.columns(3)
    b1.button("Rename", key="wl_btn_ren_cat", on_click=_rename_category, args=(lst,), width="stretch")
    b2.button("", key="wl_btn_up", icon=":material/arrow_upward:", help="Move up", on_click=_move_category,
              args=(lst, -1), width="stretch")
    b3.button("", key="wl_btn_down", icon=":material/arrow_downward:", help="Move down", on_click=_move_category,
              args=(lst, 1), width="stretch")
    n = next(len(c["items"]) for c in cats if c["name"] == ss.wl_ed_cat)
    st.checkbox(f"Confirm: delete it{f' and its {n} symbols' if n else ''}",
                key="wl_del_cat_ok")
    st.button("Delete category", key="wl_btn_del_cat", icon=":material/delete:", on_click=_delete_category,
              args=(lst,), width="stretch")

    items = {i["tv"]: f"{c['name']} › {i['tv']}" for c in cats for i in c["items"]}
    if not items:
        return
    st.divider()
    st.markdown("**Symbol**")
    if ss.get("wl_ed_item") not in items:
        ss.wl_ed_item = next(iter(items))
    st.selectbox("Symbol", list(items), key="wl_ed_item", format_func=items.get,
                 label_visibility="collapsed")
    st.selectbox("Move to", names, key="wl_ed_target")
    m1, m2 = st.columns(2)
    m1.button("Move", key="wl_btn_move", icon=":material/drive_file_move:", on_click=_move_item, args=(lst,),
              width="stretch")
    m2.button("Remove", key="wl_btn_remove", icon=":material/delete:", on_click=_remove_item, args=(lst,),
              width="stretch")


def _direction(v: float) -> str:
    return "flat" if pd.isna(v) or v == 0 else ("up" if v > 0 else "down")


def watchlist_rows(cats: list[dict], lst: str, quotes: pd.DataFrame):
    payload = {"list": lst, "selected": ss.wl_symbol, "cats": []}
    for cat in cats:
        rows = []
        for i in cat["items"]:
            last, chg, pct, _ = _quote(quotes, i["yahoo"])
            rows.append({"tv": i["tv"], "sym": i["tv"].rpartition(":")[2], "name": i["label"],
                         "last": _fmt_price(last), "chg": _fmt_chg(chg),
                         "pct": _fmt_chg(pct, pct=True), "dir": _direction(chg)})
        payload["cats"].append({"name": cat["name"], "rows": rows})
    WATCHLIST(data=payload, key="wl_list", on_pick_change=partial(_on_pick, "wl_list"),
              on_move_change=partial(_on_move, "wl_list", lst),
              on_edit_change=partial(_on_edit, "wl_list", lst))


def panel(doc: dict, lst: str, quotes: pd.DataFrame):
    cats = doc["lists"][lst]
    st.html(PANEL_CSS)
    with st.container(key="wl_panel", gap="xsmall"):
        # One toolbar row, icon-only menus (tooltips name them), as in TradingView
        c_sel, c1, c2, c3, c4 = st.columns([4.2, 1, 1, 1, 1], gap="xxsmall",
                                           vertical_alignment="center")
        c_sel.selectbox("Watch-list", list(doc["lists"]), key="wl_active",
                        on_change=_set_active, label_visibility="collapsed")
        with c1.popover("", icon=":material/add:", width="stretch",
                        help="Add a symbol (ETF, stock, ETC, crypto)"):
            _symbol_menu(cats, lst)
        with c2.popover("", icon=":material/create_new_folder:", width="stretch",
                        help="Create a category"):
            _category_menu(lst)
        with c3.popover("", icon=":material/edit:", width="stretch",
                        help="Edit: rename, reorder or delete categories; move or remove "
                             "symbols"):
            _edit_menu(cats, lst)
        with c4.popover("", icon=":material/menu:", width="stretch",
                        help="Watch-lists: create, rename or delete"):
            _lists_menu(doc, lst)

        with st.container(height=PANEL_LIST_HEIGHT, border=False):
            if not cats:
                st.caption("No category yet: create one with the folder button.")
            else:
                watchlist_rows(cats, lst, quotes)


# --------------------------------------------------------------------------
# Left: chart
# --------------------------------------------------------------------------
def chart(item: dict | None, quotes: pd.DataFrame):
    symbol = item["tv"] if item else "TVC:SPX"
    last, chg, pct, ccy = _quote(quotes, item["yahoo"]) if item else (float("nan"),) * 3 + ("",)
    label = (item or {}).get("label") or ""
    if not label and item and item["yahoo"] in quotes.index:
        name = quotes.loc[item["yahoo"]].get("short_name")
        label = name if isinstance(name, str) else ""
    color = GREY if pd.isna(chg) or chg == 0 else (GREEN if chg > 0 else RED)
    price = "" if pd.isna(last) else (
        f'<span style="font-size:1.15rem;font-weight:600;margin-left:14px">{_fmt_price(last)}'
        f'</span> <span style="color:{GREY}">{html.escape(ccy)}</span> '
        f'<span style="color:{color};margin-left:8px">{_fmt_chg(chg)} ({_fmt_chg(pct, True)})'
        "</span>")
    st.markdown(
        f'<div style="padding:2px 0 6px"><span style="font-size:1.15rem;font-weight:700">'
        f'{html.escape(symbol)}</span> <span style="color:{GREY};margin-left:8px">'
        f"{html.escape(label)}</span>{price}</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 2])
    interval = c1.selectbox("Interval", list(TV_INTERVALS), index=5, key="wl_interval")
    style = c2.selectbox("Chart type", list(TV_STYLES), key="wl_style")
    studies = c3.multiselect("Indicators", list(TV_STUDIES), key="wl_studies")
    tradingview_widget({
        "autosize": False, "width": "100%", "height": CHART_HEIGHT, "symbol": symbol,
        "interval": TV_INTERVALS[interval], "timezone": "exchange", "theme": "dark",
        "style": TV_STYLES[style], "locale": "en", "backgroundColor": "#12151a",
        "gridColor": "rgba(255, 255, 255, 0.06)", "allow_symbol_change": True,
        "withdateranges": True, "hide_side_toolbar": False, "details": False,
        "calendar": False, "save_image": True, "studies": [TV_STUDIES[s] for s in studies],
        "support_host": "https://www.tradingview.com",
    }, CHART_HEIGHT, alt=f"TradingView chart of {symbol}")


# --------------------------------------------------------------------------
def render():
    doc = wl.load()
    if warning := wl.storage_status():
        st.warning(warning, icon=":material/cloud_off:")
    if ss.get("wl_active") not in doc["lists"]:
        ss.wl_active = doc["active"]
    lst = ss.wl_active
    items = [i for c in doc["lists"][lst] for i in c["items"]]
    if ss.get("wl_symbol") not in {i["tv"] for i in items}:
        ss.wl_symbol = items[0]["tv"] if items else None
    item = next((i for i in items if i["tv"] == ss.wl_symbol), None)
    quotes = _quotes(tuple(sorted({i["yahoo"] for i in items if i["yahoo"]})))

    c_chart, c_panel = st.columns([3.2, 1], gap="small")
    with c_chart:
        chart(item, quotes)
    with c_panel:
        panel(doc, lst, quotes)
    st.caption("Chart: TradingView embed widget (the symbol can also be changed in its toolbar; "
               "drawings are not saved). Last / Chg / Chg%: Yahoo Finance, refreshed every "
               "5 min, exchange delays apply; change vs previous close. Click a row to chart "
               "it; drag rows or category titles to reorder. Watch-lists are saved locally in "
               "user_data/watchlists.json.")
