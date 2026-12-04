# Browser extension: the chat in Chrome's side panel

[extension/](./) is a Chrome extension (Manifest V3) that opens the same chat in the side panel, next to
the course page a student is reading. To try it: `chrome://extensions` → Developer mode → Load unpacked → choose
the `extension/` folder, then click its toolbar icon.

- It is only the window: it calls the API (default `https://localhost:8443`, from `docker compose up -d`). The search,
  the index and the LLM key stay on the server; an extension can be unpacked by anyone, so it never holds a key.
- It asks for the invite code once, keeps it and sends it as `X-Invite-Code` with every request. Another server
  needs its own code: it answers 401, and the code is asked again. Sign out (under ⚙) removes the code from its
  storage, for a shared computer; the code stays valid, to sign in again.
- Permissions: the side panel, its own storage (the invite code, the study year and the server address) and the
  API's address. It reads no web pages. Another server address can be set under ⚙; Chrome then asks
  once for that address only. Only https addresses are accepted, since the invite code goes with every request.
  The one exception is `http://localhost:8000` (or `127.0.0.1:8000`), the API on this computer, where the code never
  leaves it. Use that one if Chrome does not trust the self-signed certificate of `https://localhost:8443` (README,
  "Running it"): with an untrusted certificate every request fails.
- Like the web page, it asks the study year again when a new academic year starts: it keeps the academic year the
  year was given in and sends it as `year_given_in`; from an earlier academic year the API answers 409.
- For real students the API would run inside the BUas network (as the BUas LLM service does) and check a BUas login
  on every request; that login needs BUas IT to register the app, so invite codes stand in for it.
