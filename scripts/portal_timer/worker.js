// Starts the portal workflow on time (PORTAL-TIMER). GitHub creates scheduled runs hours late and drops most of them;
// a run started through its API begins within seconds. Cloudflare calls scheduled() at the times in wrangler.toml,
// which tests/test_workflows.py keeps equal to the workflow's own schedule. That schedule stays as the fallback.
//
// GITHUB_TOKEN is a secret of the Worker: a fine-grained token for this repository with the Actions permission only.
// There is no fetch handler on purpose: nobody can start a run by opening an address.
const URL = "https://api.github.com/repos/matt-hardman15/sparvi-site/actions/workflows/portal.yml/dispatches";
const TRIES = 3;

async function start(token, wait) {
  let problem;
  for (let i = 0; i < TRIES; i++) {
    if (i) await new Promise((done) => setTimeout(done, wait * i));
    let reply;
    try {
      reply = await fetch(URL, {
        method: "POST",
        headers: {
          Accept: "application/vnd.github+json",
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
          "User-Agent": "portal-timer",   // GitHub refuses a request without one
        },
        body: JSON.stringify({ ref: "main" }),
      });
    } catch (error) {
      problem = `no answer from GitHub (${error.message})`;
      continue;
    }
    if (reply.ok) return;
    problem = `GitHub answered ${reply.status}`;
    if (reply.status < 500) break;   // a bad token or a renamed workflow: asking again does not help
  }
  throw new Error(`portal run not started: ${problem}`);   // shows as a failed event in the Worker's log
}

export default {
  async scheduled(event, env) {
    await start(env.GITHUB_TOKEN, Number(env.RETRY_WAIT_MS ?? 10000));
  },
};
