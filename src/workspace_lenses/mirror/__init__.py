"""The R2 model mirror behind the CDN: copy Hub repos at pinned shas (``hf_mirror``), add
local-only files such as fitted lenses (``local``), warm the CDN (``warm``) and purge
changed index objects from it (``purge``). Credentials come from the environment."""
