# Security policy

## Reporting a vulnerability

Please report security vulnerabilities privately. Do not open a public issue
or pull request for them.

1. **GitHub (preferred).** Go to the repository's
   [Security tab](https://github.com/UT-Computational-NE/dt-tools/security)
   and click "Report a vulnerability". This opens a private report that only
   the maintainers can see.
2. **Email.** If you don't use GitHub, or the form isn't available, email the
   maintainer, Nick Luciano, at nicholas.luciano@austin.utexas.edu.

Include what you found, how to reproduce it, and which commit you tested.

## Supported versions

Only the latest `master` receives security fixes. There are no older release
lines.

## What to expect

The maintainers acknowledge a report within 5 business days, on a best-effort
basis. There is no committed deadline for a fix.

## Dependencies

- **`xs_tools` and `ml_tools`.** These are private repositories that outside
  reporters can't reach. Report a vulnerability in them to dt-tools through
  the channels above, and the maintainers forward it.
- **Public dependencies**, such as numpy and scipy. Report a vulnerability in
  them to that project.

## Disclosure and credit

After a fix lands, the maintainers publish a GitHub security advisory. It
credits the reporter, unless the reporter asks not to be named.
