# Security Policy

## Supported Versions

Security fixes land on the current release line.

| Version         | Supported |
| --------------- | --------- |
| 3.x (current)   | Yes       |
| 2.x             | No        |
| 1.x             | No        |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

If you believe you have found a security vulnerability in SALT, please report
it privately using **GitHub Private Vulnerability Reporting**:

1. Open the [Security tab](https://github.com/oteomamo/SALT/security) of this
   repository.
2. Click **Advisories** → **Report a vulnerability**.
3. Fill in the form with the details below.

### What to include in your report

- A descriptive summary of the vulnerability.
- Detailed steps to reproduce the issue. For SALT this is often a crafted
  input: a document, a session folder, or a staged file name. Attach the
  proof-of-concept file or script when you can.
- The affected version(s) and platform(s).
- The potential impact and severity.

### What to expect

- We aim to acknowledge receipt within a few days.
- We will triage the issue and keep you updated on progress toward a patch.
- Once the vulnerability is resolved and an update is released, we will
  publish a security advisory and credit you for the discovery (if you wish
  to be credited).

## Where SALT processes untrusted input

Reports about these areas are especially valuable:

- **Document ingestion.** PDFs and text files are parsed by
  `salt/chat/pdfio.py` (built on pypdf) through `salt@`, `attach@`, `/doc`,
  `salt --doc` and the `salt_ingest_document` and `salt_compress` tools of
  `salt-mcp`. A document must never run code or write outside the session
  folder. One made to use up the time or the memory of the machine is worth
  a report as well.
- **Saved sessions.** A conversation under `salt/chat/sessions/` keeps its
  state in a pickle file (`state.pkl`), a format that can run code while it
  is read. SALT takes only numbers, text and lists of them from it and
  refuses a file that names anything to be run. It also refuses a folder
  with a link in it, which could lead what it writes to a file elsewhere.
  So opening a session folder somebody else made runs nothing. What the
  folder says still reaches the model as memory. Reports of a way around
  this are welcome, as are reports about anything that lets a remote input
  write into a session folder.
- **Path handling.** Conversation ids and staged file names resolve to
  directories and files under the repository. Anything that lets them
  escape those directories is a vulnerability.
- **`salt-mcp`.** The client of this server is often a model that acts on
  text from elsewhere. It can read every conversation in the sessions
  folder, add to it and hide lines of it. By default it can also have any
  `.pdf`, `.html`, `.htm`, `.txt`, `.md`, `.rst` or `.text` file read that
  your account can read. `--doc-root` limits those to one folder and
  `--read-only` refuses every change. A way around either flag is a
  vulnerability. The server talks to the program that started it and opens
  no port.
- **`saltChat --mcp`.** The file names programs, and saltChat starts them
  with your rights, so read a file somebody else wrote before you use it.
  It can also name addresses. What the model writes into a call goes to
  the server there, and saltChat asks no other server that this one names.
  A tool runs after a yes at the prompt, or without one when the `allow`
  list of that file names it. What a tool returns is text from outside.
  Anything in it that starts a tool you did not allow, that makes saltChat
  itself ask another server, or that passes for a message of yours, is a
  vulnerability.
- **Roster files.** An entry of a roster can name any command to start
  (`spawn.command`), and `/worker start` or `--workers-autostart` runs it.
  Read a roster somebody else wrote before you pass it to `--roster`, as
  you would read a script.
- **Model replies.** What a model says is printed without the control codes
  a terminal obeys, such as the ones that clear the screen or fill the
  clipboard.
- **File access.** A conversation folder holds what was said, the text of
  the attached files and what the tools of `--mcp` returned. SALT creates
  it for your account alone. Folders made by earlier versions keep the
  rights they had, and `chmod 700 salt/chat/sessions` closes them all to
  other accounts.
- **Model loading.** Model weights are fetched from Hugging Face and run
  locally through transformers or vLLM. Python code that a model repository
  brings along runs only when you pass `--trust-remote-code`.

Vulnerabilities in the third-party stack itself (torch, transformers,
pypdf, vLLM) are best reported to those projects, but a private report
here as well helps us pin or work around an affected version quickly.
