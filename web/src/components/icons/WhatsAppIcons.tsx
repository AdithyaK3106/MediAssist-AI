import React from 'react';

export const TailIn: React.FC<{ className?: string }> = ({ className = '' }) => (
  <svg
    viewBox="0 0 8 13"
    width="8"
    height="13"
    className={`absolute -left-2 top-0 pointer-events-none ${className}`}
    fill="currentColor"
  >
    <path d="M1.533 3.568 8 12.193V1H2.812C1.042 1 .474 2.156 1.533 3.568z" />
  </svg>
);

export const TailOut: React.FC<{ className?: string }> = ({ className = '' }) => (
  <svg
    viewBox="0 0 8 13"
    width="8"
    height="13"
    className={`absolute -right-2 top-0 pointer-events-none ${className}`}
    fill="currentColor"
  >
    <path d="M6.467 3.568 0 12.193V1h5.188c1.77 0 2.338 1.156 1.279 2.568z" />
  </svg>
);

export const DoubleTick: React.FC<{
  status?: 'sending' | 'sent' | 'delivered' | 'read';
  className?: string;
}> = ({ status = 'read', className = '' }) => {
  const isRead = status === 'read';
  const colorClass = isRead ? 'text-[#53bdeb]' : 'text-[var(--text-muted)]';

  return (
    <svg
      viewBox="0 0 16 11"
      width="16"
      height="11"
      className={`inline-block ml-1 select-none ${colorClass} ${className}`}
      fill="currentColor"
    >
      <path d="M11.15 1.1 5.3 7.4 2.1 4.2.7 5.6 5.3 10.2 12.55 2.5 11.15 1.1zm3.7 1.4-7.25 7.7-.7-.7 6.55-6.95 1.4-.05z" />
    </svg>
  );
};
