SYNOPTIC BI: COMPLETE REPO (December 3, 2026)

This zip is the whole app, laid out exactly as GitHub needs it:

  app.py  macro_core.py  ai_assistant.py  banking.py  banking_ui.py  batch_ui.py
  charts.py  data_sources.py  interpret.py  memo.py  routing.py
  requirements.txt  Dockerfile  DEPLOY.md
  pages/Bank_Financials.py  pages/Macro_Outlook.py  pages/Fed_Impact.py
  .streamlit/config.toml

NOT INCLUDED: pages/Opportunity_Engine.py (I never had a copy). Restore it from your GitHub history
into the pages folder, as described in chat.

HOW TO UPLOAD (GitHub website)
1. Unzip on a computer.
2. In your repo: Add file > Upload files. Select EVERYTHING inside the unzipped folder
   (including the pages folder) and drag it in together, so the folder structure is kept.
   On a Mac, press Cmd+Shift+. in Finder to see the hidden .streamlit folder.
3. Commit. Render redeploys.
4. Delete any leftover copies such as "app (1).py", "app-4.py" or pages/Macro_Quant.py.

CHECK
The Home page now warns you if any page file is missing, and the app finds page files even if the
folder is "Pages" or a file was saved as "Macro_Outlook (1).py".
