# Publish your project to GitHub (beginner-friendly)

Your repository has been prepared but is not published. You should read README.md, run the experiment, and confirm the results before publishing. Do not upload private patient data or unrelated personal files.

1. Extract the ZIP on your laptop and open the folder in VS Code.
2. Follow the commands in README.md to run it.
3. Sign in at https://github.com and create a new repository named `federated-healthcare-ai`.
4. Choose Public only if you want recruiters to see the files. Create it empty (no generated README).
5. In VS Code Terminal from the project folder, run these commands (install Git first if absent):
   ```powershell
   git init
   git add .
   git status
   git commit -m "Add reproducible federated healthcare AI experiment"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/federated-healthcare-ai.git
   git push -u origin main
   ```
   Replace YOUR_USERNAME with your actual GitHub username. Check `git status` before committing: `data/diabetic_data.csv`, `.venv/`, and caches must not be staged.
6. Confirm that GitHub displays README.md and the charts. Open the repository link from a signed-out browser to verify public visibility if you selected Public.
7. Add your repository link to your LinkedIn Featured section. Make sure you understand the interview questions before making any first-person technical claims about the work.

Suggested GitHub description: Patient-disjoint comparison of centralized and simulated federated logistic regression on UCI hospital readmission data, with reproducible evaluation and subgroup audit.

Suggested topics: machine-learning, federated-learning, healthcare-ai, python, logistic-regression, fedavg, reproducible-research.

Do not claim this code guarantees patient privacy or that extensive real-world clinical deployment has been completed. Choose a software license only if you are authorized to license all the original project material.
