/** 评论分析结果的共享存储：评论分析页写入，评论明细页读取。 */

export type Prediction = { label: number; label_name: string; confidence: number; is_uncertain: boolean }
export type Review = { text: string; result?: Prediction; id: number }

const STORAGE_KEY = 'review-analysis-results-v2'

export function loadReviews(): Review[] {
  try {
    const value = sessionStorage.getItem(STORAGE_KEY)
    const parsed = value ? (JSON.parse(value) as Review[]) : []
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export function saveReviews(reviews: Review[]): void {
  try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(reviews)) } catch {}
}
