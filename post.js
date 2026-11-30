// Math: $$...$$ on its own line is centred; inside a sentence it stays
// inline. Doing this as a marked extension keeps Markdown from altering
// the LaTeX, and leaves $$ inside code untouched.
function mathExtension(name, level, rule, displayMode) {
  return {
    name,
    level,
    start(src) {
      const index = src.indexOf("$$");
      // block math only interrupts a paragraph from the start of a line
      if (level === "block" && src[index - 1] !== "\n") return;
      return index < 0 ? undefined : index;
    },
    tokenizer(src) {
      const match = rule.exec(src);
      if (match) return { type: name, raw: match[0], tex: match[1] };
    },
    renderer(token) {
      return katex.renderToString(token.tex, {
        displayMode,
        throwOnError: false, // show bad LaTeX in red, keep the page
      });
    },
  };
}

marked.use({
  extensions: [
    mathExtension(
      "blockMath",
      "block",
      /^\$\$((?:(?!\$\$)[\s\S])+?)\$\$[ \t]*(?:\n+|$)/,
      true,
    ),
    mathExtension(
      "inlineMath",
      "inline",
      /^\$\$((?:(?!\$\$)[^\n])+?)\$\$/,
      false,
    ),
  ],
});

// The bundled Python grammar leaves function calls uncoloured, which
// makes call-heavy code look unhighlighted. Colour any name directly
// followed by "(", except keywords such as if( or while(.
hljs.getLanguage("python").contains.push({
  className: "title",
  begin:
    /\b(?!(?:and|assert|await|elif|else|for|if|in|is|lambda|not|or|return|while|with|yield)\b)[A-Za-z_]\w*(?=\()/,
});

// Each post page names its Markdown file: <main data-markdown="posts/x.md">.
// Title, date and preview tags are written in the HTML, because link-preview
// crawlers may not run this script.
async function renderPost() {
  const path = document.querySelector("main").dataset.markdown;
  const content = document.getElementById("content");

  // no-cache: revalidate, so edits show up without a hard refresh
  const res = await fetch(path, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);

  // Raw HTML in the markdown is passed through unsanitised. That's fine
  // for posts you write yourself; don't use this for untrusted input.
  content.innerHTML = marked.parse(await res.text());

  // Image paths are relative to the .md file (so they also work in an editor
  // preview), not to this page.
  const base = new URL(path, location.href);
  content.querySelectorAll("img[src]").forEach((img) => {
    img.src = new URL(img.getAttribute("src"), base);
  });

  // Only blocks with a language tag are highlighted; the rest stay plain.
  content
    .querySelectorAll('pre code[class*="language-"]')
    .forEach((block) => hljs.highlightElement(block));
}

renderPost().catch((err) => {
  console.error(err);
  document.getElementById("content").textContent = "Couldn't load this post.";
});
