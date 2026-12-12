const esbuild = require("esbuild");

async function main() {
  await esbuild.build({
    entryPoints: ["src/extension.ts"],
    bundle: true,
    format: "cjs",
    minify: true,
    sourcemap: false,
    sourcesContent: false,
    platform: "node",
    outfile: "dist/extension.js",
    external: ["vscode"],
    logLevel: "info",
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
