"""Effective index membership: the shipped indices (official, indices.REGISTRY)
plus my own index groups and memberships (private, in my workspace).

One resolver for every consumer: the catalog and cache tables, the Index
filter and the CAPM benchmark assignment. Official membership comes from the
registry and cannot be removed; user-assigned membership is shown with the
suffix " (mine)" so the two are never confused (the filter reads both as the
group name).

Workspace data (workspace.load()):
  groups  {group id: {"name": str, "benchmark": str}}   my own groups
  members {ticker: [group id, ...]}                     my assignments, to my
                                                        groups or to shipped indices
"""
from __future__ import annotations

import re

import indices

USER_SUFFIX = " (mine)"
MAX_GROUPS = 100
MAX_NAME = 60
_ID_PREFIX = "my_"


def _ws_data(data=None) -> dict:
    if data is not None:
        return data
    import workspace as ws
    try:
        return ws.load()
    except Exception:                                                # noqa: BLE001
        return {}


def custom_groups(data=None) -> dict:
    """{group id: {"name", "benchmark"}} of my own groups."""
    g = _ws_data(data).get("groups") or {}
    return {k: v for k, v in g.items() if isinstance(v, dict) and v.get("name")}


def user_members(data=None) -> dict:
    """{ticker: [group id]} of my own assignments (unknown groups dropped)."""
    known = set(indices.REGISTRY) | set(custom_groups(data))
    out = {}
    for t, ids in (_ws_data(data).get("members") or {}).items():
        ids = [i for i in (ids or []) if i in known]
        if ids:
            out[t] = ids
    return out


def all_groups(data=None) -> list:
    """Every group: [{"id", "name", "kind": official|custom, "benchmark"}],
    shipped indices first."""
    out = [{"id": d.id, "name": d.name, "kind": "official", "benchmark": d.benchmark}
           for d in indices.REGISTRY.values()]
    out += [{"id": k, "name": v["name"], "kind": "custom",
             "benchmark": v.get("benchmark") or ""}
            for k, v in sorted(custom_groups(data).items(), key=lambda kv: kv[1]["name"])]
    return out


def name_of(gid: str, data=None) -> str:
    d = indices.REGISTRY.get(gid)
    if d is not None:
        return d.name
    return (custom_groups(data).get(gid) or {}).get("name", gid)


def groups_of(ticker: str, data=None) -> list:
    """[(group id, source)] with source "official" or "user" (an official
    membership also assigned by me is listed once, as official)."""
    out = [(i, "official") for i in indices.official_ids(ticker)]
    have = {i for i, _ in out}
    out += [(i, "user") for i in user_members(data).get(ticker, []) if i not in have]
    return out


def label(ticker: str, data=None) -> str:
    """The Index column: official names, then mine with the " (mine)" suffix."""
    return ", ".join(name_of(i, data) + ("" if src == "official" else USER_SUFFIX)
                     for i, src in groups_of(ticker, data))


def labels_for(tickers, data=None) -> dict:
    data = _ws_data(data)
    return {t: label(t, data) for t in tickers}


def plain_name(text: str) -> str:
    """A group name from the Index column (suffix and earlier names removed)."""
    text = str(text).strip()
    if text.endswith(USER_SUFFIX):
        text = text[: -len(USER_SUFFIX)].strip()
    return indices.group_name(text)


# --- edits (my workspace only) ---------------------------------------------------------
def _clean_name(name) -> str:
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    if not name or len(name) > MAX_NAME:
        raise ValueError(f"A group name needs 1–{MAX_NAME} characters.")
    return name


def _new_id(name: str, taken) -> str:
    base = _ID_PREFIX + (re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") or "group")
    gid, n = base[:40], 2
    while gid in taken:
        gid, n = f"{base[:36]}_{n}", n + 1
    return gid


def save_group(name: str, benchmark: str = "", gid: str | None = None) -> str:
    """Create (gid None) or update one of my groups; returns its id. The name
    may not be the one of a shipped index or of another of my groups."""
    import cache_store as cs
    import workspace as ws
    name = _clean_name(name)
    benchmark = str(benchmark or "").strip().upper()
    if benchmark and (not cs.is_valid_ticker(benchmark) or cs.is_private(benchmark)):
        raise ValueError(f"{benchmark}: enter a valid public benchmark ticker.")
    if indices.id_of(name) is not None:
        raise ValueError(f"'{name}' is a shipped index: choose another name.")
    out = {}

    def fn(d):
        groups = d["groups"]
        if any(k != gid and v.get("name", "").casefold() == name.casefold()
               for k, v in groups.items()):
            raise ValueError(f"You already have a group named '{name}'.")
        if gid is None and len(groups) >= MAX_GROUPS:
            raise ValueError(f"At most {MAX_GROUPS} groups.")
        if gid is not None and gid not in groups:
            raise ValueError("Unknown group.")
        key = gid or _new_id(name, set(groups) | set(indices.REGISTRY))
        groups[key] = {"name": name, "benchmark": benchmark}
        out["id"] = key
    ws._update(fn)
    return out["id"]


def delete_group(gid: str):
    """Delete one of my groups and my assignments to it."""
    import workspace as ws

    def fn(d):
        d["groups"].pop(gid, None)
        for t in list(d["members"]):
            ids = [i for i in d["members"][t] if i != gid]
            if ids:
                d["members"][t] = ids
            else:
                d["members"].pop(t)
    ws._update(fn)


def set_members(ticker: str, gids):
    """My memberships of `ticker` (shipped or my groups; official ones need
    not be listed: they cannot be removed)."""
    import workspace as ws
    known = set(indices.REGISTRY) | set(custom_groups())
    official = set(indices.official_ids(ticker))
    ids = []
    for g in gids or []:
        if g not in known:
            raise ValueError(f"Unknown group {g!r}.")
        if g not in official and g not in ids:
            ids.append(g)

    def fn(d):
        if ids:
            d["members"][ticker] = ids
        else:
            d["members"].pop(ticker, None)
    if ids != user_members().get(ticker, []):
        ws._update(fn)


def id_from_text(text: str, data=None):
    """A group id from a name typed or shown in a table (None if unknown)."""
    name = plain_name(text)
    gid = indices.id_of(name)
    if gid:
        return gid
    for k, v in custom_groups(data).items():
        if v["name"].casefold() == name.casefold():
            return k
    return None


def check_backup(groups, members, valid_ticker) -> None:
    """Validate the groups/members of a backup (ValueError)."""
    if not isinstance(groups, dict) or not isinstance(members, dict):
        raise ValueError("'groups'/'members' have the wrong type")    # noqa: TRY004
    if len(groups) > MAX_GROUPS:
        raise ValueError("'groups': too many items")
    for k, v in groups.items():
        if not (isinstance(k, str) and k.startswith(_ID_PREFIX) and len(k) <= 60
                and isinstance(v, dict)):
            raise ValueError("invalid group")
        _clean_name(v.get("name"))
        b = v.get("benchmark", "")
        if not isinstance(b, str) or (b and not valid_ticker(b)):
            raise ValueError(f"group '{str(v.get('name'))[:40]}': invalid benchmark")
    known = set(indices.REGISTRY) | set(groups)
    for t, ids in members.items():
        if not valid_ticker(t) or not isinstance(ids, list) or len(ids) > MAX_GROUPS \
                or not all(isinstance(i, str) and i in known for i in ids):
            raise ValueError(f"invalid index membership for {t!r}")
