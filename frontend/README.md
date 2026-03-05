# Ghost Network Frontend

React-based frontend for the Ghost Network fraud detection system.

## Features

- **Dashboard**: Overview of claims and risk statistics
- **Claim Submission**: Form to submit new claims for fraud analysis
- **Claims List**: Browse and filter all claims with pagination
- **Network Visualization**: Interactive D3.js graph visualization of claim networks
- **Investigation Reports**: Detailed AI-generated investigation reports

## Tech Stack

- **Framework**: React 18 with TypeScript
- **Build Tool**: Vite
- **Routing**: React Router v6
- **State Management**: Zustand + TanStack Query
- **Styling**: Tailwind CSS
- **Network Visualization**: D3.js
- **Charts**: Recharts
- **Icons**: Lucide React

## Getting Started

### Prerequisites

- Node.js 18+
- npm or yarn

### Installation

```bash
cd frontend
npm install
```

### Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

Edit `.env` to set your API base URL:

```
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

### Development

```bash
npm run dev
```

The app will be available at `http://localhost:3000`

### Build

```bash
npm run build
```

Production files will be in `dist/`

### Preview Production Build

```bash
npm run preview
```

## Project Structure

```
frontend/
├── src/
│   ├── components/     # Reusable components
│   ├── pages/          # Page components
│   ├── services/       # API services
│   ├── hooks/          # Custom hooks
│   ├── types/          # TypeScript types
│   ├── utils/          # Utility functions
│   ├── App.tsx         # Main app component
│   ├── main.tsx        # Entry point
│   └── index.css       # Global styles
├── public/             # Static assets
├── index.html          # HTML template
├── package.json        # Dependencies
├── vite.config.ts      # Vite configuration
├── tailwind.config.js  # Tailwind CSS configuration
└── tsconfig.json       # TypeScript configuration
```

## Pages

### Dashboard (`/dashboard`)
- Overview statistics
- Recent claims list
- Quick action links

### Submit Claim (`/submit`)
- Multi-step claim submission form
- Real-time validation
- Fraud analysis on submission

### Claims List (`/claims`)
- Paginated claims table
- Search and filters
- Sort by multiple fields

### Network Visualization (`/network/:claimId`)
- Interactive D3.js network graph
- Node details on click
- Zoom and pan support

### Investigation Report (`/investigation/:claimId`)
- AI-generated investigation summary
- Agent analysis results
- Recommendations

## API Integration

The frontend communicates with the backend via REST API:

```typescript
// Score a claim
const score = await claimsApi.scoreClaim(claimData)

// Get network data
const network = await claimsApi.getNetwork(claimId)

// Get investigation report
const report = await investigationApi.getReport(claimId)
```

## Styling

The app uses Tailwind CSS with custom color schemes for risk levels:

- **Success**: Green (low risk)
- **Warning**: Amber/Yellow (medium risk)
- **Danger**: Red (high risk)

Custom components are defined in `index.css`:

```tsx
<Button variant="primary">Click me</Button>
```

## Development Notes

- All API calls are made through the `api` service
- State management uses TanStack Query for server state
- Client state uses Zustand (if needed)
- Forms use controlled components
- Network visualization uses D3.js force simulation

## Browser Support

- Chrome (latest)
- Firefox (latest)
- Safari (latest)
- Edge (latest)
