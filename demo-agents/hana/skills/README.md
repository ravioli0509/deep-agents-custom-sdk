# Skills

Procedures inlined into the coordinator's or investigator's prompt, one
directory per skill with a `SKILL.md` (YAML frontmatter, then the procedure).
None yet.

To add one, create `skills/<skill-name>/SKILL.md` and list it in
`config/app/hana-agent.<env>.yaml`:

```yaml
agent:
  coordinator_skills: [<skill-name>]    # or investigator_skills
```
