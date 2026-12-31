# Before you post: commits, pull requests and replies

The agent drafts the text. The person approves it. Nothing is committed, pushed,
opened or posted until the person answers.

## Ask before you write

Do not draft a commit message or a pull request body from an inference about intent.
Ask four short questions, then draft:

- What are you shipping? (one line)
- Why does it exist? (the fault, or the question that started the cycle)
- What did you run? Name the commands and paste the counts. Do not guess a number.
- Who reviews it?

Present the whole draft, not a summary of it: subject, body, branch name, and the
commands you ran with their real output. Then ask once:

> Approve, or tell me what to change.

A yes commits it. An amendment rewrites the draft and asks again. Silence is not
approval. If a question is already answered by the cycle record — the spec, plan or
issue — say which one you read it from instead of asking.

## What never goes out unasked

- A commit, a push, a pull request, an issue, or a reply on someone else's work.
- A number that did not come from a run of the final commit.
- A claim about what was measured when no measurement is in front of you.
- Personal detail, private hostnames, addresses, ports, credentials or account paths,
  in copy, comments, alt text or an example. Published material cannot be unsent.

## Links that belong to the project

These are project links, not leaks. Name them plainly; do not mask or hedge them:

- `satyrn.ai` and its pages
- `github.com/satyrn-ai/<repository>`
- the project tracking server named by this repository's skills

A privacy hook that flags one of these is a configuration gap, not a finding. Report
it to the person and stop; do not delete the link to make a check pass, and do not
add an exclusion without being asked.

Anything outside that list — a home network, a personal account, a machine path,
a port on a private host — is personal. Keep it out of every record.

## After a reviewer answers

Answer each point briefly with what changed and the commit. Run the review loop
again after the push. Post the reply only after the person approves it.
