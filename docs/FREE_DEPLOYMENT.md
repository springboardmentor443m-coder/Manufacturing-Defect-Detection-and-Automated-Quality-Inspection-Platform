# Free demo deployment: Render and Neon

This option uses a Render Free web service and a Neon Free PostgreSQL database. It is for an internship demo, not an always-on manufacturing system. No paid resources are defined in `render.yaml`.

1. Create a Neon Free project and copy its PostgreSQL connection string. Keep it private.
2. In Render, connect GitHub and create a Blueprint from the `sivasankar-rachamadugu` branch. Select the repository's `render.yaml`. If Render cannot access the mentor's repository, its owner must grant access to the Render GitHub app, or you can deploy from a personal fork of your branch.
3. In the Blueprint form, set `DATABASE_URL` to the Neon connection string, `SUPERVISOR_EMAIL` to your own email, and `SUPERVISOR_PASSWORD` to a unique password of at least 10 characters. Render generates `JWT_SECRET`. Select only the Free plan shown in the file; review the dashboard before creating the service.
4. Wait for the Docker build and health check. Open the assigned `onrender.com` URL and verify `/api/health`. Sign in as the supervisor, register an engineer, and try a synthetic camera sample.

The application stores new inspection images in PostgreSQL, so they survive Render service restarts. The free web service's local disk is temporary; the synthetic demonstration model is regenerated at startup. The 15 MVTec model files and raw dataset are excluded from Git, so this public deployment initially offers the synthetic demo model only. The repository's evaluation document still reports the measured local MVTec results.

Render Free sleeps after inactivity and has limited memory. Neon Free has a storage allowance. If the application exceeds the host's limits, use the local Docker setup or a paid service after reviewing cost. Do not upload real factory images or use the demo for production quality decisions without appropriate security and model validation.
