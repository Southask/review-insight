/** CSV 评论列解析：只提取评论文本，忽略时间、星级、店铺等字段。 */

// 评论列名优先级（精确匹配，避免误取 comment_time、cus_id）
const COMMENT_COLUMN_PATTERNS = [
  /^cus_comment$/,
  /^comment(_text|_content)?$/,
  /^review(_text|_content)?$/,
  /^text$/,
  /^content$/,
  /评论内容/,
  /评价内容/,
  /^评论$/,
  /^评价$/,
  /^内容$/,
]
const COMMENT_HEADER = /^(cus_comment|comment|comment_text|comment_content|review|review_text|review_content|text|content|评价内容|评论内容|评论|评价|内容)$/i
const META_HEADER = /^(cus_id|id|.*_id|.*_time|time|.*_date|date|.*_star|star|.*_score|score|shop.*|.*_shop|label|status|user.*|nick.*)$/i
const META_COLUMN = /(^|_)(id|time|date|star|score|shop|user|nick|status|label)(_|$)|时间|日期|星级|评分|店铺|昵称|编号|标签/

/** 判断单元格是否是元数据（日期、纯数字、评分编码），这类值不作为评论分析。 */
export function isMetaValue(value: string): boolean {
  const text = value.trim()
  return !text
    || /^\d{4}[-/年]\d{1,2}[-/月]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?$/.test(text) // 日期/时间
    || /^[\d\s.,%+/-]+$/.test(text)                                                 // 纯数字
    || /^sml-str\d+$/i.test(text)                                                   // 评分编码
}

/** 解析 CSV（支持引号包裹、字段内逗号与换行、CRLF、BOM）。 */
export function parseCsv(content: string): string[][] {
  const text = content.replace(/^\ufeff/, '')
  const rows: string[][] = []
  let row: string[] = []
  let cell = ''
  let quoted = false
  const endRow = () => { row.push(cell); rows.push(row); row = []; cell = '' }

  for (let index = 0; index < text.length; index++) {
    const char = text[index]
    if (quoted) {
      if (char === '"') {
        if (text[index + 1] === '"') { cell += '"'; index += 1 } else quoted = false
      } else cell += char
    } else if (char === '"') quoted = true
    else if (char === ',') { row.push(cell); cell = '' }
    else if (char === '\r') { if (text[index + 1] === '\n') index += 1; endRow() }
    else if (char === '\n') endRow()
    else cell += char
  }
  if (cell || row.length) endRow()

  return rows
    .map((cells) => cells.map((value) => value.trim()))
    .filter((cells) => cells.some(Boolean))
}

function isHeaderRow(row: string[]): boolean {
  if (row.length === 1) return COMMENT_HEADER.test(row[0])
  return row.filter((cell) => COMMENT_HEADER.test(cell) || META_HEADER.test(cell)).length >= 2
}

/** 列名认不出时按内容特征兜底：中文多、长度长、少日期/数字的列更像评论。 */
function commentScore(values: string[]): number {
  const sample = values.slice(0, 60).filter(Boolean)
  if (!sample.length) return -1
  const usable = sample.filter((value) => !isMetaValue(value))
  if (usable.length / sample.length < 0.5) return -1
  const cjkRatio = usable.filter((value) => /[\u4e00-\u9fa5]/.test(value)).length / usable.length
  const avgLength = usable.reduce((sum, value) => sum + Math.min(value.length, 120), 0) / usable.length
  return avgLength * (0.4 + cjkRatio)
}

function pickColumn(header: string[] | null, rows: string[][]): number {
  if (header) {
    const names = header.map((name) => name.toLowerCase().replace(/^\ufeff/, '').trim())
    for (const pattern of COMMENT_COLUMN_PATTERNS) {
      const index = names.findIndex((name) => pattern.test(name) && !META_COLUMN.test(name))
      if (index >= 0) return index
    }
  }
  const width = Math.max(0, ...rows.map((row) => row.length))
  let best = -1
  let bestScore = 0
  for (let column = 0; column < width; column++) {
    const score = commentScore(rows.map((row) => row[column] || ''))
    if (score > bestScore) { bestScore = score; best = column }
  }
  return best
}

/** 从 CSV 文本中提取评论正文，自动跳过表头与日期/数字等非评论文本。 */
export function extractComments(content: string): string[] {
  const grid = parseCsv(content)
  if (!grid.length) return []

  const header = isHeaderRow(grid[0]) ? grid[0] : null
  let rows = header ? grid.slice(1) : grid
  const column = pickColumn(header, rows)
  if (column < 0) return []
  if (!header && COMMENT_HEADER.test(rows[0]?.[column] || '')) rows = rows.slice(1)

  return rows
    .map((row) => (row[column] || '').trim())
    .filter((text) => !isMetaValue(text))
}
