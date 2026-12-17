# Build General Tools

**Buttermilk is a general tool. Never build a feature for one specific client or project.** Prefer simplicity and generalisability over completeness.

- **Treat a project's request as evidence of a need.** Work out the general need behind it and build the simplest thing that serves any project. If there is no general need, the work belongs in that project's own repository.
- **Leave project specifics out.** Keep project names, data shapes, one-off migrations, and reconciliation of a single project's results out of code, config, tests, and docs.
- **Add as little as possible.** Before adding an option, command, or module, check whether something existing already does the job or can be made simpler. Don't add settings for hypothetical uses.
- **If someone else does it better, don't do it here.** Use the existing library, tool, or service, and delete our version if we have one. Buttermilk holds only what nothing else does well.
