// Fixed report IDs, derived from the principle (mirrors REQUIREMENT_CODES in the backend)
const REQUIREMENT_CODES: Record<string, string> = {
    fairness: 'ER-01',
    transparency: 'ER-02',
    privacy: 'ER-03',
    accountability: 'ER-04',
};

/** "fairness" -> "ER-01 fairness" */
export const withRequirementCode = (principle: string) =>
    REQUIREMENT_CODES[principle] ? `${REQUIREMENT_CODES[principle]} ${principle}` : principle;
