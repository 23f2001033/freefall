// Shared helpers for building the challenges document with docx-js.
const d = require("docx");

const FONT = "Calibri";
const INK = "1F2328";
const MUTED = "5F6368";
const ACCENT = "1F5FBF";
const RULE = "C9CED6";
const HEAD_FILL = "EEF2F8";

const W = 9638; // A4 text width at 1" margins (11906 - 2*1134) in DXA

function runs(text, base = {}) {
  // **bold** and `code` inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new d.TextRun({ text: text.slice(last, m.index), ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new d.TextRun({ text: tok.slice(2, -2), bold: true, ...base }));
    else out.push(new d.TextRun({ text: tok.slice(1, -1), font: "Consolas", size: 19, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new d.TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) =>
  new d.Paragraph({ children: runs(text, opts.run || {}), spacing: { after: 120, line: 276 }, ...opts.para });

const H1 = (text) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, children: [new d.TextRun(text)] });
const H2 = (text) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_2, children: [new d.TextRun(text)] });

const Bullet = (text, level = 0) =>
  new d.Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 60, line: 264 } });

const Label = (label, text) =>
  new d.Paragraph({
    children: [new d.TextRun({ text: label + "  ", bold: true, color: ACCENT }), ...runs(text)],
    spacing: { after: 100, line: 276 },
  });

function Table(header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const border = { style: d.BorderStyle.SINGLE, size: 4, color: RULE };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, w, head) =>
    new d.TableCell({
      width: { size: w, type: d.WidthType.DXA },
      borders,
      shading: head ? { type: d.ShadingType.CLEAR, color: "auto", fill: HEAD_FILL } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new d.Paragraph({ children: runs(String(text), head ? { bold: true, size: 19 } : { size: 19 }), spacing: { after: 0 } })],
    });
  return new d.Table({
    width: { size: total, type: d.WidthType.DXA },
    columnWidths: widths,
    rows: [
      new d.TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r) => new d.TableRow({ children: r.map((c, i) => cell(c, widths[i], false)) })),
    ],
  });
}

const Spacer = () => new d.Paragraph({ children: [], spacing: { after: 60 } });

function document(children, { title, subtitle }) {
  return new d.Document({
    creator: "Freefall",
    title,
    styles: {
      default: { document: { run: { font: FONT, size: 22, color: INK } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: ACCENT }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: INK }, paragraph: { spacing: { before: 220, after: 80 }, keepNext: true, outlineLevel: 1 } },
      ],
    },
    numbering: {
      config: [
        {
          reference: "bullets",
          levels: [
            { level: 0, format: d.LevelFormat.BULLET, text: "\u2022", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } },
            { level: 1, format: d.LevelFormat.BULLET, text: "\u2013", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 240 } } } },
          ],
        },
      ],
    },
    sections: [
      {
        properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
        footers: {
          default: new d.Footer({
            children: [
              new d.Paragraph({
                alignment: d.AlignmentType.RIGHT,
                children: [new d.TextRun({ text: subtitle + "  \u00B7  ", color: MUTED, size: 16 }), new d.TextRun({ children: [d.PageNumber.CURRENT], color: MUTED, size: 16 })],
              }),
            ],
          }),
        },
        children,
      },
    ],
  });
}

module.exports = { d, P, H1, H2, Bullet, Label, Table, Spacer, document, W, MUTED, ACCENT, runs };
