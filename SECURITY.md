# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security-sensitive reports.

Instead, open a private security advisory on GitHub if you have access, or file a
minimal public issue asking maintainers for a private contact channel. We will
coordinate remediation and disclosure timelines with you.

## Scope

Reports we treat as in scope include:

- Credential or secret handling in the CLI and optional LLM judge transport
- Unsafe deserialization or path handling in dataset loaders and report writers
- Dependency vulnerabilities affecting default offline evaluation

Out of scope: issues that require `--llm-judge` with a user-controlled endpoint unless they affect offline mode.