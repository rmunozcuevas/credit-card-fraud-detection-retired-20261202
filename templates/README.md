# Report template alternatives

These n8n workflows produce stand-alone HTML sections from the fraud project's recorded results. The full course report is preserved at Git tag `liked-report-774bdd1`.

| Workflow | Opening | Best fit |
| --- | --- | --- |
| review-queue.n8n.json | A detector can reach 99.61% accuracy and miss every fraud case. | Results and model comparison |
| time-pattern.n8n.json | Fraud cases rose from 74 at 9 p.m. to 1,931 at 10 p.m. | Data exploration |

Import either JSON file into n8n. In **Report fields and layout**, edit the title, opening, table, interpretation, and limitation for the evidence you want to present. Execute the workflow and open the **Render report preview** node. Its output field `html` contains the complete page.

The workflows use a manual trigger and local Code nodes. The template selection and fill-in steps were adapted from the supplied document workflow. Each example uses fixed project figures and requires no model credentials.
