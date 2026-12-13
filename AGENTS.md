# Správa uploaderu

Na začátku každé práce si nejdřív načti a přečti
[společné pokyny a známé problémy v Olbrasoft/uploaders](https://github.com/Olbrasoft/uploaders/blob/main/AGENTS.md).
Z terminálu v tomto repozitáři spusť:

```bash
gh api repos/Olbrasoft/uploaders/contents/AGENTS.md --jq .content | base64 --decode
```

Centrální repozitář je soukromý. Pokud má tento terminál dočasný token jen pro
Arkados, použij pro čtení centrálního souboru výchozí přihlášení Olbrasoft
(`env -u GH_TOKEN -u GITHUB_TOKEN gh api repos/Olbrasoft/uploaders/contents/AGENTS.md --jq .content | base64 --decode`).
Potom pokračuj podle centrálních pokynů a místního README.
