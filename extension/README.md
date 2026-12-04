# Browser extension: the chat in Chrome's side panel

[extension/](./) is a Chrome extension (Manifest V3) that opens the same chat in the side panel, next to
the course page a student is reading. To try it: `chrome://extensions` → Developer mode → Load unpacked → choose
the `extension/` folder, then click its toolbar icon.

- It is only the window: it calls one API, fixed in `panel.js` (`API`): `https://localhost:8443`, from
  `docker compose up -d`. Students never enter a server address. A real deployment would put its server's name there
  and in the manifest's `host_permissions`. The search,
  the index and the LLM key stay on the server; an extension can be unpacked by anyone, so it never holds a key.
- It asks for the invite code once, keeps it and sends it as `X-Invite-Code` with every request. Another server
  needs its own code: it answers 401, and the code is asked again. Sign out (under ⚙) removes the code from its
  storage, for a shared computer; the code stays valid, to sign in again.
- Permissions: the side panel, its own storage (the invite code and the study year) and the API's address. It reads
  no web pages and can reach no other site. The API is https, since the invite code goes with every request. If
  Chrome does not trust the self-signed certificate of `https://localhost:8443` (README, "Running it"), every request
  fails: then set `API` to `http://localhost:8000`, the API on this computer over plain http (the code never leaves
  the computer; the manifest allows it).
- Like the web page, it asks the study year again when a new academic year starts: it keeps the academic year the
  year was given in and sends it as `year_given_in`; from an earlier academic year the API answers 409.
- For real students the API would run inside the BUas network (as the BUas LLM service does) and check a BUas login
  on every request; that login needs BUas IT to register the app, so invite codes stand in for it.
